"""
LLMハイブリッド型 因果推論支援ツール — Ollama (gemma3:4b) 版
================================================================
【設計思想（手書きメモより）】

  因果推論の弱点 = 未知への対処困難
          ↓
  LLMならネット上の知識でビジネスロジックを補える
          ↓
  しかし使いすぎると多重共線性・合流点バイアスで
  「使った気になる推論」になりかねない
          ↓
  現状、因果の判断（項目を減らす作業）は人間が担っている
  → 時系列 / ビジネスロジック / 思考実験
          ↓
  LLMで全情報を集めすぎると人間が判断不可能になる
          ↓
  「もっともらしい解答」をまずLLMに絞り込ませる
  → LLMが判断できないものは削除せず ⚠️フラグで残す
          ↓
  LLMが減らしたものを人間が判断する
          ↓
  人間が見やすい図（DAGの進化版）で経営者の判断に貢献

【処理フロー】
  1. CSVを読み込み（年・月対応）
  2. 統計検知: df.diff().std() でKPIが同時に大きく動いた月を自動特定
  3. LLMへ逆質問: 「○年○月に何が起きたか？10文字以内で」と問い合わせ
     → イベント名を event_name に自動反映
  4. 数値列間の相関行列を計算（scipy）
  5. 閾値フィルタで弱相関を除去（人間に渡す量を絞る第一段階）
  6. Ollamaにビジネスロジックで因果方向を推定させる
     - 判断できるもの: from/to と confidence を返す
     - 判断できないもの: must_human_review=true でフラグを立てて残す
  7. Pyvisで階層型DAGを出力
     - 緑/青の実線 = LLMが因果を確定したエッジ
     - 赤の破線    = ⚠️ 人間が判断すべきエッジ（削除しない）

セットアップ:
  pip install pandas numpy scipy pyvis requests
  ollama serve  （別ターミナルで起動）

実行例:
  python causal_tool.py --csv practice.csv
  python causal_tool.py --csv practice.csv --thresh 0.5 --chunk 4
  python causal_tool.py --csv practice.csv --no-llm --event-index 6
"""

import os, sys, re, json, time, argparse
from itertools import combinations

import numpy as np
import pandas as pd
import requests
from scipy import stats
from pyvis.network import Network


# ══════════════════════════════════════════
# 定数
# ══════════════════════════════════════════
OLLAMA_URL  = "http://localhost:11434/api/generate"
MODEL       = "gemma3:4b"
TIMEOUT     = 180
CORR_THRESH = 0.4
CHUNK_SIZE  = 4
INTERVAL    = 3

COL_HIGH    = "#2ecc71"
COL_MED     = "#3498db"
COL_LOW     = "#95a5a6"
COL_REVIEW  = "#e74c3c"

# verboseフラグ（メイン処理でargs.verboseに応じて上書き）
VERBOSE = False

def vlog(msg: str, indent: int = 0):
    """--verbose 時のみ出力する詳細ログ"""
    if VERBOSE:
        prefix = "   " * indent
        print(f"\033[2m{prefix}{msg}\033[0m")  # グレー表示


# ══════════════════════════════════════════
# 1. Ollama チェック & LLM呼び出し
# ══════════════════════════════════════════
def check_ollama():
    try:
        requests.get("http://localhost:11434", timeout=3)
    except Exception:
        print("❌ Ollamaが起動していません。")
        print("   別ターミナルで 'ollama serve' を実行してください。")
        sys.exit(1)


def call_llm(prompt: str, model: str = None) -> str:
    """429対策: リトライなし（チャンク間隔で負荷制御）"""
    use_model = model or MODEL
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": use_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 1024},
        }, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()["response"].strip()
    except requests.exceptions.Timeout:
        print(f"   ⚠️ タイムアウト（{TIMEOUT}秒）")
        return ""
    except Exception as e:
        print(f"   ❌ Ollamaエラー: {e}")
        return ""


# ══════════════════════════════════════════
# 2. CSV読み込み（年・月対応）
# ══════════════════════════════════════════
def load_csv(path: str) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "shift-jis", "cp932"]:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"✅ CSV読み込み ({enc}): {len(df)}行 × {len(df.columns)}列")
            return df
        except Exception:
            continue
    print(f"❌ {path} を読み込めませんでした。"); sys.exit(1)


def parse_time_info(df: pd.DataFrame) -> str:
    """
    年列・月列を検出してデータ期間を文字列で返す。
    例: "2024年1月 〜 2025年12月"

    対応パターン:
      - 「年」「year」「Year」を含む列 + 「月」「month」「Month」を含む列
      - 「月」列のみ（年情報なし）
      - どちらもない場合は行インデックスで代替
    """
    cols_lower = {c: c.lower() for c in df.columns}

    year_col  = next((c for c in df.columns
                      if "年" in c or "year" in c.lower()), None)
    month_col = next((c for c in df.columns
                      if "月" in c or "month" in c.lower()), None)

    if year_col and month_col:
        first = df.iloc[0]
        last  = df.iloc[-1]
        period = (f"{int(first[year_col])}年{int(first[month_col])}月 〜 "
                  f"{int(last[year_col])}年{int(last[month_col])}月")
        print(f"📅 データ期間（年+月）: {period}")
        return period

    elif month_col:
        # 月だけある場合: 年を推定（2024〜2026想定）
        months = df[month_col].dropna().astype(int).tolist()
        # 1月リセットを検出して年をまたぐか判断
        year_breaks = [i for i in range(1, len(months)) if months[i] < months[i-1]]
        if year_breaks:
            period = f"（複数年にわたる月次データ、{len(df)}ヶ月分）"
        else:
            period = f"（単年の月次データ、{months[0]}月〜{months[-1]}月）"
        print(f"📅 データ期間（月のみ）: {period}")
        return period

    else:
        period = f"（時系列インデックス 0〜{len(df)-1}）"
        print(f"📅 時系列情報: {period}")
        return period


def build_time_label(df: pd.DataFrame, idx: int) -> str:
    """特定の行のタイムスタンプを人間可読な文字列で返す"""
    year_col  = next((c for c in df.columns if "年" in c or "year" in c.lower()), None)
    month_col = next((c for c in df.columns if "月" in c or "month" in c.lower()), None)

    if year_col and month_col:
        row = df.iloc[idx]
        return f"{int(row[year_col])}年{int(row[month_col])}月（行{idx}）"
    elif month_col:
        return f"{int(df.iloc[idx][month_col])}月（行{idx}）"
    else:
        return f"行{idx}"


# ══════════════════════════════════════════
# 3. 統計的変化点検知 ＋ LLMへの逆質問
# ══════════════════════════════════════════
def detect_change_point(df: pd.DataFrame) -> tuple:
    num_df = df.select_dtypes(include=[np.number]).copy()

    # ① z-score 正規化
    means = num_df.mean()
    stds  = num_df.std() + 1e-9
    normalized = (num_df - means) / stds

    vlog("【z-score 正規化後の統計】（各列が平均0・標準偏差1に統一される）")
    for col in normalized.columns:
        vlog(f"  {col:<22} 元の平均={means[col]:.2f}  元のstd={stds[col]:.2f}", 1)

    # ② 差分の絶対値合計
    diff_abs = normalized.diff().abs()
    diff_abs.iloc[0] = 0

    vlog("\n【各行の変化量（diff().abs()）】（前月との差の絶対値）")
    for i, row in diff_abs.iterrows():
        top = row.nlargest(3)
        vlog(f"  行{i:>2}: 合計={row.sum():.3f}  "
             f"大きい列→ {', '.join(f'{c}:{v:.2f}' for c,v in top.items())}", 1)

    change_scores = diff_abs.sum(axis=1)
    event_index   = int(change_scores.idxmax())
    return event_index, change_scores


def name_event_with_llm(df: pd.DataFrame, event_index: int, model: str) -> str:
    """
    LLMへの逆質問: 統計で特定した月を渡し、イベント名を10文字以内で返させる。

    変化量が大きかった上位3KPIも文脈として渡すことで精度を向上させる。

    Returns:
        event_name: イベント名（例: "関税引き上げ"）
    """
    time_label = build_time_label(df, event_index)

    # 変化量トップ3のKPI名を文脈として渡す
    num_df     = df.select_dtypes(include=[np.number])
    normalized = (num_df - num_df.mean()) / (num_df.std() + 1e-9)
    diff_row   = normalized.diff().abs().iloc[event_index]
    top_cols   = diff_row.nlargest(3).index.tolist()

    prompt = (
        f"あなたは日本のビジネス環境と社会情勢に精通したアナリストです。\n\n"
        f"【観測事実】\n"
        f"時期: {time_label}\n"
        f"この時期に特に大きく動いたKPI: {', '.join(top_cols)}\n\n"
        f"【推論の指示】\n"
        f"上記のKPIが「同時に・急激に」変化した原因として、以下の観点から外部要因を推論してください。\n"
        f"社内の努力や施策ではなく、外部で起きた出来事（企業がコントロールできないもの）を探してください。\n\n"
        f"推論の視点（この順番で検討）:\n"
        f"1. 社会的バズ・トレンド: SNSで話題になった出来事、ブームの到来・終焉\n"
        f"2. 経済・政策イベント: 金利変動、為替変動、規制の改正、補助金の開始・終了\n"
        f"3. 地政学・国際情勢: 貿易摩擦、関税変更、国際的な供給不足\n"
        f"4. 季節・社会行事: 年度替わり、大型連休、自然災害、スポーツイベント\n"
        f"5. 競合・業界動向: 大手の参入・撤退、業界全体に影響した規制や事件\n\n"
        f"【出力ルール】\n"
        f"- 日本語で10文字以内のイベント名のみを出力する\n"
        f"- 説明・理由・記号は一切不要\n"
        f"- 例: '米国関税引上げ' / 'インフル流行' / '年度末駆込需要' / 'AI投資ブーム'\n\n"
        f"イベント名:"
    )

    print(f"\n🦙 LLMにイベント名を質問中（{time_label} / 変化上位: {top_cols}）...")
    raw = call_llm(prompt, model)

    if not raw:
        return "外部イベント"

    # 余分な記号・改行・引用符を除去
    name = re.sub(r'["""\'「」『』\(\)\n\r]', "", raw.strip())
    name = re.split(r"[。、\n]", name)[0].strip()
    name = name[:15]   # 安全のため15文字でトリム

    print(f"   ✅ イベント名決定: 「{name}」")
    return name if name else "外部イベント"


# ══════════════════════════════════════════
# 4. 相関ペア抽出（第二段階フィルタ）
# ══════════════════════════════════════════
def extract_pairs(df: pd.DataFrame, threshold: float) -> list:
    num_df = df.select_dtypes(include=[np.number])
    all_pairs = []
    kept = []

    vlog(f"【全ペアの相関係数】（閾値|r|={threshold} で絞り込み）")
    for c1, c2 in combinations(num_df.columns, 2):
        valid = num_df[[c1, c2]].dropna()
        if len(valid) < 3:
            continue
        r, p = stats.pearsonr(valid[c1], valid[c2])
        keep  = abs(r) >= threshold
        mark  = "✓" if keep else "✗"
        vlog(f"  {mark} {c1} × {c2:<22} r={r:+.3f}  p={p:.4f}  "
             f"{'→ 採用' if keep else '→ 除外（弱すぎ）'}", 1)
        if keep:
            kept.append({"a": c1, "b": c2,
                         "r": round(float(r), 3),
                         "p": round(float(p), 4)})

    kept.sort(key=lambda x: abs(x["r"]), reverse=True)
    print(f"\n📊 第一段階フィルタ（|r|≥{threshold}）: "
          f"全ペア中 {len(kept)}ペアを採用")
    for p in kept:
        bar = "█" * int(abs(p["r"]) * 16)
        print(f"   {p['a']} ↔ {p['b']:<22} r={p['r']:+.3f}  {bar}")
    return kept


# ══════════════════════════════════════════
# 4. LLMへの因果方向推定（核心部分）
# ══════════════════════════════════════════
SYSTEM_PROMPT = """You are a business causal inference analyst.
You receive correlation pairs from real business KPI data and determine causal direction
using business logic, time-series reasoning, and thought experiments.

CRITICAL RULES:
1. For each pair, determine which variable is the CAUSE and which is the EFFECT.
2. If you are NOT confident, set must_human_review=true. DO NOT delete uncertain pairs.
3. Flag must_human_review=true when:
   - Multicollinearity is suspected (both driven by a hidden third variable)
   - Collider/confounder bias is possible
   - Bidirectional causality is plausible
   - Time-series order is ambiguous
4. Return ONLY a JSON array. No markdown, no explanation.

Output format:
[
  {
    "from": "cause variable name",
    "to": "effect variable name",
    "confidence": "high|medium|low",
    "must_human_review": false,
    "review_reason": "reason if must_human_review is true, else empty string",
    "reasoning": "1-sentence business logic rationale in Japanese"
  }
]"""


def query_llm_causality(pairs: list, context: str, period: str,
                         chunk_size: int, interval: int) -> list:
    """
    ペアをchunk_sizeずつ分割してLLMに送り、因果エッジのリストを返す。
    """
    if not pairs:
        return []

    chunks     = [pairs[i:i+chunk_size] for i in range(0, len(pairs), chunk_size)]
    all_edges  = []

    print(f"\n🤖 LLMによる因果推論（{len(pairs)}ペア → {len(chunks)}チャンク）")
    print(f"   モデル: {MODEL}  チャンクサイズ: {chunk_size}  間隔: {interval}秒")

    for idx, chunk in enumerate(chunks, 1):
        print(f"\n── チャンク {idx}/{len(chunks)} ──────────────────────")
        for p in chunk:
            print(f"   {p['a']} ↔ {p['b']}  r={p['r']:+.3f}")

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Context: {context}\n"
            f"Data period: {period}\n\n"
            f"Correlation pairs to analyze:\n"
            f"{json.dumps(chunk, ensure_ascii=False, indent=2)}\n\n"
            f"Return ONLY the JSON array:"
        )

        raw = call_llm(prompt)
        if not raw:
            print("   ⚠️ 応答なし。このチャンクはスキップ。")
            continue

        # JSON抽出
        raw_clean = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
        m = re.search(r"\[[\s\S]*?\]", raw_clean)
        if not m:
            print(f"   ⚠️ JSON解析失敗。生レスポンス: {raw_clean[:80]}")
            continue

        try:
            edges = json.loads(m.group())
            review_count = sum(1 for e in edges if e.get("must_human_review"))
            print(f"   ✅ {len(edges)}件取得  "
                  f"（確定: {len(edges)-review_count}件 / "
                  f"⚠️ 要確認: {review_count}件）")
            for e in edges:
                flag = "⚠️ " if e.get("must_human_review") else "  "
                print(f"   {flag}{e.get('from','?')} → {e.get('to','?')}"
                      f"  [{e.get('confidence','?')}]  {e.get('reasoning','')[:40]}")
            all_edges.extend(edges)
        except json.JSONDecodeError as ex:
            print(f"   ⚠️ JSONパースエラー: {ex}")
            continue

        if idx < len(chunks):
            print(f"   💤 {interval}秒待機...")
            time.sleep(interval)

    review_total = sum(1 for e in all_edges if e.get("must_human_review"))
    print(f"\n📋 LLM推論完了: 合計{len(all_edges)}件")
    print(f"   ✅ LLM確定エッジ: {len(all_edges)-review_total}件")
    print(f"   ⚠️ 要人間判断エッジ: {review_total}件")
    return all_edges


# ══════════════════════════════════════════
# 5. --no-llm 時のフォールバック（相関のみ）
# ══════════════════════════════════════════
def pairs_to_edges_fallback(pairs: list) -> list:
    """
    LLMなしの場合、全ペアを must_human_review=True として返す。
    （人間がすべて判断する必要があることを明示）
    """
    edges = []
    for p in pairs:
        edges.append({
            "from": p["a"], "to": p["b"],
            "confidence": "low",
            "must_human_review": True,
            "review_reason": "LLMなしモード：因果方向は人間が判断してください",
            "reasoning": f"相関係数 r={p['r']:+.3f}",
        })
    return edges


# ══════════════════════════════════════════
# 6. エッジへの相関係数付与
# ══════════════════════════════════════════
def enrich_edges_with_corr(edges: list, df: pd.DataFrame,
                            event_name: str, event_index: int) -> list:
    """
    各エッジに実測の相関係数 r・p値を付与する。

    イベントノードの扱い:
      - CSVにイベント名と一致（または部分一致）する数値列があれば、その実データを使用
        （例: イベント名「売上増加」→ 列「売上_万円」がある場合）
      - 一致する列がなければ、event_index を境にした 0/1 ダミー変数を使用

    KPI同士:
      - 両方の列がCSVに存在する場合はそのまま Pearson 相関を計算
    """
    num_df = df.select_dtypes(include=[np.number])
    n      = len(df)

    # ── イベントノードの実数列を探す ──
    # 列名にイベント名の主要語が含まれるものを候補とする
    event_series = None
    keywords = re.sub(r"[ぁ-んァ-ン一-龥a-zA-Z0-9]", lambda m: m.group(),
                      event_name)  # イベント名をそのまま使用
    for col in num_df.columns:
        # 部分一致（2文字以上の共通部分）
        if any(kw in col for kw in event_name if len(kw) >= 2):
            event_series = num_df[col].values.astype(float)
            print(f"   📌 イベント列を発見: 「{col}」を {event_name} の実測値として使用")
            break

    if event_series is None:
        # 一致列なし → ダミー変数（0/1）を使用
        event_series = np.array([0.0] * event_index + [1.0] * (n - event_index))
        print(f"   📌 実測列なし → ダミー変数（行{event_index}以降=1）で代替")

    enriched = []
    vlog("\n【エッジごとの相関係数計算】")
    for e in edges:
        src = e.get("from", "")
        tgt = e.get("to", "")
        e2  = dict(e)

        if "r" in e2 and e2["r"] is not None:
            vlog(f"  {src} → {tgt}: r={e2['r']} （既存値を使用）", 1)
            enriched.append(e2)
            continue

        try:
            if src == event_name:
                x = event_series
                y = num_df[tgt].values.astype(float) if tgt in num_df.columns else None
                src_type = "イベント(ダミー/実測)"
            elif tgt == event_name:
                x = num_df[src].values.astype(float) if src in num_df.columns else None
                y = event_series
                src_type = "イベント(ダミー/実測)"
            else:
                x = num_df[src].values.astype(float) if src in num_df.columns else None
                y = num_df[tgt].values.astype(float) if tgt in num_df.columns else None
                src_type = "実測×実測"

            if x is not None and y is not None:
                valid = ~(np.isnan(x) | np.isnan(y))
                if valid.sum() >= 3:
                    r, p = stats.pearsonr(x[valid], y[valid])
                    e2["r"] = round(float(r), 3)
                    e2["p"] = round(float(p), 4)
                    vlog(f"  {src} → {tgt:<22} [{src_type}]  "
                         f"r={r:+.3f}  p={p:.4f}  N={valid.sum()}", 1)
                else:
                    e2["r"] = e2["p"] = None
                    vlog(f"  {src} → {tgt}: 有効データ不足（N={valid.sum()}）", 1)
            else:
                e2["r"] = e2["p"] = None
                vlog(f"  {src} → {tgt}: 列が見つからず計算不可", 1)
        except Exception as ex:
            e2["r"] = e2["p"] = None
            vlog(f"  {src} → {tgt}: エラー {ex}", 1)

        enriched.append(e2)

    return enriched


# ══════════════════════════════════════════
# 7. トポロジカルソートでレベルを割り当て
# ══════════════════════════════════════════
def assign_levels_topological(edges: list, event_name: str) -> dict:
    """
    Kahn's algorithm（トポロジカルソート）でノードのレベルを計算する。
    これにより「原因が左、結果が右」の流れが自然に再現される。

    ルール:
      - event_name は強制的にレベル0（最左）
      - 入力辺がないノードはレベル0
      - あるノードのレベル = 全ての親ノードのレベルの最大値 + 1
      - ⚠️フラグ（must_human_review）のエッジも向きを参考にレベルに反映する
    """
    from collections import defaultdict, deque

    # グラフ構築
    children  = defaultdict(set)   # src → {tgt}
    parents   = defaultdict(set)   # tgt → {src}
    all_nodes = set()

    all_nodes.add(event_name)
    for e in edges:
        src, tgt = e.get("from",""), e.get("to","")
        if not src or not tgt: continue
        all_nodes.add(src)
        all_nodes.add(tgt)
        children[src].add(tgt)
        parents[tgt].add(src)

    # Kahn's algorithm
    levels   = {event_name: 0}
    in_count = {n: len(parents[n]) for n in all_nodes}
    queue    = deque([n for n in all_nodes if in_count[n] == 0])

    while queue:
        node = queue.popleft()
        cur_level = levels.get(node, 0)
        for child in children[node]:
            new_level = cur_level + 1
            levels[child] = max(levels.get(child, 0), new_level)
            in_count[child] -= 1
            if in_count[child] == 0:
                queue.append(child)

    for n in all_nodes:
        if n not in levels:
            levels[n] = 1

    vlog("\n【トポロジカルソート結果】（Kahn's algorithm）")
    for lv in sorted(set(levels.values())):
        nodes_at = [n for n,l in levels.items() if l==lv]
        vlog(f"  レベル{lv}: {' / '.join(nodes_at)}", 1)

    return levels


# ══════════════════════════════════════════
# 8. 研究論文スタイル DAGグラフ出力
# ══════════════════════════════════════════
def build_graph(edges: list, event_name: str, output_path: str) -> None:
    if not edges:
        print("⚠️ 表示できるエッジがありません。"); return

    net = Network(
        height="860px", width="100%",
        directed=True, bgcolor="#ffffff", font_color="#1a1a1a",
    )

    # ── トポロジカルソートでレベルを計算（左→右の流れを保証）──
    levels     = assign_levels_topological(edges, event_name)
    max_level  = max(levels.values()) if levels else 1

    # ── ノード収集 ──
    node_roles = {}
    for e in edges:
        for key in ["from", "to"]:
            n = e.get(key, "")
            if n and n not in node_roles:
                node_roles[n] = "kpi"
    node_roles[event_name] = "root"

    # ── 影響力スコアを計算（出次数 × |r|の合計）──
    # 「どれだけ多くのノードに、強い相関で影響を与えているか」
    influence = {n: 0.0 for n in node_roles}
    for e in edges:
        src   = e.get("from", "")
        r_val = abs(e.get("r") or 0.3)
        if src in influence:
            influence[src] += r_val

    NODE_SIZE_MIN  = 18
    NODE_SIZE_MAX  = 55
    FONT_SIZE_MIN  = 11
    FONT_SIZE_MAX  = 16

    max_inf = max(influence.values()) if influence else 1.0
    max_inf = max(max_inf, 0.01)

    vlog("\n【影響力スコア】（出次数 × |r| の合計 → ノードサイズに変換）")
    for name, score in sorted(influence.items(), key=lambda x: -x[1]):
        ratio = score / max_inf
        size  = round(NODE_SIZE_MIN + ratio * (NODE_SIZE_MAX - NODE_SIZE_MIN))
        vlog(f"  {name:<24} score={score:.3f}  ratio={ratio:.2f}  → size={size}", 1)

    def calc_size(name):
        if name == event_name:
            return NODE_SIZE_MAX
        ratio = influence.get(name, 0) / max_inf
        return round(NODE_SIZE_MIN + ratio * (NODE_SIZE_MAX - NODE_SIZE_MIN))

    def calc_font(name):
        if name == event_name:
            return FONT_SIZE_MAX
        ratio = influence.get(name, 0) / max_inf
        return round(FONT_SIZE_MIN + ratio * (FONT_SIZE_MAX - FONT_SIZE_MIN))

    # ── ノード追加 ──
    ROLE_STYLE = {
        "root": {"bg": "#E8751A", "border": "#9D4E0F", "font": "#ffffff"},
        "kpi":  {"bg": "#EAF4FF", "border": "#2C5F8A", "font": "#1a2a3a"},
    }
    for name, role in node_roles.items():
        s    = ROLE_STYLE[role]
        lv   = levels.get(name, 1)
        sz   = calc_size(name)
        fsz  = calc_font(name)
        inf_score = round(influence.get(name, 0), 3)
        net.add_node(
            name, label=name,
            level=lv,
            shape="ellipse",
            color={"background": s["bg"], "border": s["border"],
                   "highlight": {"background": "#FFD700", "border": "#B8860B"}},
            font={"color": s["font"], "size": fsz,
                  "face": "Meiryo UI, Yu Gothic, sans-serif"},
            size=sz,
            margin=10,
            title=(
                f"<b>{name}</b><br>"
                f"役割: {'根ノード（外部イベント）' if role == 'root' else 'KPI変数'}<br>"
                f"影響力スコア: {inf_score}（出次数×|r|の合計）<br>"
                f"階層レベル: {lv} / {max_level}"
            ),
        )

    # ── エッジ追加（相関係数をラベルに表示）──
    review_count = 0
    for e in edges:
        src = e.get("from", "")
        tgt = e.get("to", "")
        if not src or not tgt: continue
        if src not in node_roles or tgt not in node_roles: continue

        must_review = e.get("must_human_review", False)
        confidence  = e.get("confidence", "medium")
        reasoning   = e.get("reasoning", "")
        review_rsn  = e.get("review_reason", "")
        r_val       = e.get("r")      # 相関係数（付与済み）
        p_val       = e.get("p")

        # エッジラベル: 相関係数があれば表示、なければ確信度
        if r_val is not None:
            r_str   = f"r={r_val:+.2f}"
            p_str   = f"p={p_val:.3f}" if p_val is not None else ""
            label   = r_str
        else:
            r_str   = "—"
            p_str   = ""
            label   = {"high": "高", "medium": "中", "low": "低"}.get(confidence, "?")

        if must_review:
            color, width, dash = COL_REVIEW, 1.8, True
            label = f"⚠ {r_str}" if r_val is not None else "⚠ 要確認"
            review_count += 1
        elif confidence == "high":
            color, width, dash = COL_HIGH, 2.5, False
        elif confidence == "medium":
            color, width, dash = COL_MED, 1.8, False
        else:
            color, width, dash = COL_LOW, 1.2, False

        tooltip_lines = [
            f"<b>{src} → {tgt}</b>",
            f"相関係数: {r_str}",
        ]
        if p_str:
            tooltip_lines.append(f"p値: {p_str}")
            sig = "有意 (p<0.05)" if p_val is not None and p_val < 0.05 else "非有意"
            tooltip_lines.append(f"有意性: {sig}")
        tooltip_lines.append(f"LLM確信度: {confidence}")
        tooltip_lines.append(f"根拠: {reasoning}")
        if must_review:
            tooltip_lines.append(
                f"<b style='color:{COL_REVIEW}'>⚠ 要人間判断: {review_rsn}</b>"
            )
        tooltip = "<br>".join(tooltip_lines)

        net.add_edge(
            src, tgt,
            label=label,
            color={"color": color, "highlight": "#E8751A"},
            width=width, dashes=dash,
            font={"size": 10, "color": "#333",
                  "strokeWidth": 2, "strokeColor": "#ffffff",
                  "align": "middle"},
            arrows={"to": {"enabled": True, "scaleFactor": 0.85, "type": "arrow"}},
            smooth={"type": "cubicBezier", "forceDirection": "horizontal",
                    "roundness": 0.4},
            title=tooltip,
        )

    # ── 階層レイアウト（Hierarchical LR）＋ズーム範囲制限 ──
    net.set_options("""{
      "layout": {
        "hierarchical": {
          "enabled": true,
          "direction": "LR",
          "sortMethod": "directed",
          "levelSeparation": 230,
          "nodeSpacing": 120,
          "treeSpacing": 160,
          "blockShifting": true,
          "edgeMinimization": true,
          "parentCentralization": true
        }
      },
      "physics": {"enabled": false},
      "interaction": {
        "hover": true,
        "tooltipDelay": 80,
        "navigationButtons": true,
        "keyboard": true,
        "zoomView": true,
        "zoomSpeed": 0.5,
        "minZoom": 0.4,
        "maxZoom": 2.0
      },
      "nodes": {
        "borderWidth": 1.5,
        "shadow": {"enabled": true, "color": "rgba(0,0,0,0.10)",
                   "size": 6, "x": 2, "y": 2}
      }
    }""")

    net.save_graph(output_path)

    # ── HTMLカスタマイズ（ヘッダー・凡例・サマリー注入）──
    n_total    = len(edges)
    n_decided  = n_total - review_count

    html_inject = f"""
<style>
  body {{font-family:'Meiryo UI','Yu Gothic','Helvetica Neue',sans-serif;
         background:#f4f6f8; margin:0}}
  #mynetwork {{border:1px solid #cdd5e0 !important; border-radius:6px;
               background:#fff !important; margin:8px}}
  /* ── ヘッダー ── */
  #hdr {{padding:14px 20px 12px; background:#fff;
          border-bottom:2px solid #1A3D5C}}
  #hdr h1 {{margin:0; font-size:16px; font-weight:700;
             color:#1A3D5C; letter-spacing:.02em}}
  #hdr p  {{margin:4px 0 0; font-size:11px; color:#7a8899}}
  /* ── 凡例（左下固定）── */
  #legend {{position:fixed; bottom:16px; left:16px; z-index:9999;
            background:#fff; border:1px solid #cdd5e0;
            border-radius:8px; padding:14px 18px;
            font-size:11px; color:#333; min-width:230px;
            box-shadow:0 3px 12px rgba(0,0,0,.10)}}
  #legend h3 {{margin:0 0 10px; font-size:12px; font-weight:700;
               color:#1A3D5C; border-bottom:1px solid #e0e6ee;
               padding-bottom:6px}}
  .leg  {{display:flex; align-items:center; gap:9px; margin:6px 0}}
  .nd   {{width:14px; height:14px; border-radius:50%;
          border:1.5px solid rgba(0,0,0,.2); flex-shrink:0}}
  .ln   {{width:32px; height:2.5px; border-radius:2px; flex-shrink:0}}
  .da   {{width:32px; height:0; border-top:2.5px dashed; flex-shrink:0}}
  /* ── サマリー（右上固定）── */
  #summary {{position:fixed; top:72px; right:16px; z-index:9999;
             background:#fff; border:1px solid #cdd5e0;
             border-radius:8px; padding:12px 16px;
             font-size:11px; color:#555;
             box-shadow:0 3px 12px rgba(0,0,0,.10)}}
  #summary h3 {{margin:0 0 8px; font-size:12px; font-weight:700;
                color:#1A3D5C}}
  #summary table {{border-collapse:collapse}}
  #summary td   {{padding:3px 8px}}
  #summary td:first-child {{color:#888}}
  #summary td:last-child  {{font-weight:600; color:#1A3D5C; text-align:right}}
  .warn {{color:{COL_REVIEW} !important}}
  /* ── 手法注記（右下固定）── */
  #method {{position:fixed; bottom:16px; right:16px; z-index:9999;
            background:#fff; border:1px solid #cdd5e0;
            border-radius:8px; padding:10px 14px;
            font-size:10px; color:#999; max-width:250px;
            line-height:1.7; box-shadow:0 3px 12px rgba(0,0,0,.10)}}
</style>

<div id="hdr">
  <h1>因果構造 DAG — 手書きメモ思想準拠版</h1>
  <p>
    手法: 相関フィルタ（第一段階）＋ LLMビジネスロジック推論（第二段階）&nbsp;|&nbsp;
    レイアウト: 階層型 左→右 &nbsp;|&nbsp;
    赤破線 = 人間が判断すべき箇所
  </p>
</div>

<div id="legend">
  <h3>凡例</h3>
  <div style="font-size:10px;color:#aaa;margin-bottom:4px">ノード</div>
  <div class="leg">
    <div class="nd" style="background:#E8751A;border-color:#9D4E0F"></div>
    根ノード（外部イベント / 起点）
  </div>
  <div class="leg">
    <div class="nd" style="background:#EAF4FF;border-color:#2C5F8A"></div>
    KPI変数
  </div>
  <div style="font-size:10px;color:#aaa;margin:8px 0 4px">因果エッジ（LLM判定）</div>
  <div class="leg">
    <div class="ln" style="background:{COL_HIGH}"></div>高確信（因果明確）
  </div>
  <div class="leg">
    <div class="ln" style="background:{COL_MED}"></div>中確信
  </div>
  <div class="leg">
    <div class="ln" style="background:{COL_LOW}"></div>低確信
  </div>
  <div class="leg">
    <div class="da" style="border-color:{COL_REVIEW}"></div>
    <b style="color:{COL_REVIEW}">⚠ 要人間判断</b>（LLMが保留）
  </div>
</div>

<div id="summary">
  <h3>📋 推論サマリー</h3>
  <table>
    <tr><td>総エッジ数</td><td>{n_total}</td></tr>
    <tr><td>LLM確定</td><td>{n_decided}</td></tr>
    <tr><td class="warn">⚠ 要人間判断</td>
        <td class="warn">{review_count}</td></tr>
    <tr><td>根ノード</td><td>{event_name}</td></tr>
  </table>
</div>

<div id="method">
  <b>分析フロー（手書きメモ準拠）</b><br>
  ① 相関行列で候補を絞り込み<br>
  ② LLMがビジネスロジックで因果方向を推定<br>
  ③ 判断できないものは⚠️フラグで保留（削除しない）<br>
  ④ 赤破線箇所のみ人間が最終判断
</div>
"""

    with open(output_path, "r", encoding="utf-8") as f:
        html = f.read()
    html = html.replace("<body>", "<body>" + html_inject, 1)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n✅ グラフ出力: {output_path}")
    print(f"   総エッジ: {n_total}件  LLM確定: {n_decided}件  "
          f"⚠ 要人間判断: {review_count}件")
    print(f"\n👉 open {output_path}")


# ══════════════════════════════════════════
# メイン
# ══════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LLMハイブリッド型 因果推論支援ツール（手書きメモ思想準拠版）"
    )
    parser.add_argument("--csv",         default="practice.csv",
                        help="入力CSVファイル")
    parser.add_argument("--output",      default="causal_graph.html",
                        help="出力HTMLファイル")
    parser.add_argument("--thresh",      type=float, default=CORR_THRESH,
                        help=f"相関係数の閾値（デフォルト: {CORR_THRESH}）")
    parser.add_argument("--chunk",       type=int,   default=CHUNK_SIZE,
                        help=f"1チャンクのペア数（デフォルト: {CHUNK_SIZE}）")
    parser.add_argument("--interval",    type=int,   default=INTERVAL,
                        help=f"チャンク間隔秒数（デフォルト: {INTERVAL}秒）")
    parser.add_argument("--context",     type=str,   default="ビジネスKPIの月次データ",
                        help="データの背景説明（LLMへのコンテキスト）")
    parser.add_argument("--model",       default=MODEL,
                        help=f"Ollamaモデル名（デフォルト: {MODEL}）")
    parser.add_argument("--no-llm",      action="store_true",
                        help="LLMを使わず全ペアを⚠️フラグで出力")
    parser.add_argument("--event-index", type=int,   default=None,
                        help="外部イベント開始行（--no-llm時のオプション）")
    parser.add_argument("--event-name",  type=str,   default="外部イベント",
                        help="根ノードのラベル名")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="各計算ステップの詳細をターミナルに表示する")
    args = parser.parse_args()

    MODEL   = args.model
    VERBOSE = args.verbose

    if VERBOSE:
        print("\033[2m" + "─"*60)
        print("  --verbose モード: 各計算の中身をリアルタイムで表示します")
        print("  （グレーのテキストが詳細ログです）")
        print("─"*60 + "\033[0m")

    # ── CSV読み込み + 時間情報解析 ──────────────────────────
    df     = load_csv(args.csv)
    period = parse_time_info(df)

    # ── STEP A: 統計的変化点検知 ────────────────────────────
    print("\n📈 統計的変化点を検知中（df.diff().std()ベース）...")
    event_index, change_scores = detect_change_point(df)
    time_label = build_time_label(df, event_index)

    print(f"   変化スコア（上位5行）:")
    for i, score in change_scores.nlargest(5).items():
        marker = " ← 最大変化（イベント候補）" if i == event_index else ""
        print(f"   行{i:>3} {build_time_label(df, i):<20} スコア={score:.3f}{marker}")

    # --event-index が手動指定されている場合は上書き
    if args.event_index is not None:
        event_index = args.event_index
        time_label  = build_time_label(df, event_index)
        print(f"   ※ --event-index={event_index} が指定されたため手動値を使用")

    # ── STEP B: LLMへ逆質問（イベント名を自動決定）───────────
    event_name = args.event_name   # デフォルト値

    if not args.no_llm:
        check_ollama()
        # event_name が既にカスタム指定されていれば質問スキップ
        if args.event_name == "外部イベント":
            event_name = name_event_with_llm(df, event_index, MODEL)
        else:
            print(f"\n📌 --event-name が指定されました: 「{args.event_name}」（LLQ質問スキップ）")
    else:
        print(f"\n📌 --no-llm モード: イベント名=「{event_name}」（行{event_index}）")

    print(f"\n🏷️  根ノード確定: 「{event_name}」（{time_label}以降をイベント後と判定）")

    # ── STEP C: 相関ペア抽出（KPI間・第二段階フィルタ）───────────
    pairs = extract_pairs(df, args.thresh)
    if not pairs:
        print(f"⚠️ |r|≥{args.thresh} のペアがありません。--thresh を下げてください。")
        sys.exit(0)

    # ── STEP C2: イベントノード → 各KPI のエッジを先に生成 ────────
    # ダミー変数（イベント前=0 / イベント後=1）と各KPI列の相関を計算し、
    # 閾値を超えたものをイベント起点エッジとして追加する
    # ※ここで作られたエッジが根ノードをグラフに接続する
    print(f"\n🔗 イベント→KPI エッジを生成中（ダミー変数相関）...")
    num_df_for_event = df.select_dtypes(include=[np.number])

    # 年・月列は除外（時間軸であってKPIではない）
    time_cols = [c for c in num_df_for_event.columns
                 if any(kw in c for kw in ["年", "月", "year", "month", "date", "time"])]
    kpi_cols  = [c for c in num_df_for_event.columns if c not in time_cols]

    n_rows    = len(df)
    dummy     = np.array([0.0] * event_index + [1.0] * (n_rows - event_index))
    event_edges = []

    for col in kpi_cols:
        vals  = num_df_for_event[col].values.astype(float)
        valid = ~(np.isnan(dummy) | np.isnan(vals))
        if valid.sum() < 3:
            continue
        r, p = stats.pearsonr(dummy[valid], vals[valid])
        if abs(r) < args.thresh:
            print(f"   ✗ {col:<22} r={r:+.3f}  → 閾値未満のためスキップ")
            continue

        # 有意性に応じて確信度を決定
        if p < 0.01 and abs(r) >= 0.7:
            conf = "high"
        elif p < 0.05:
            conf = "medium"
        else:
            conf = "low"

        event_edges.append({
            "from":              event_name,
            "to":                col,
            "confidence":        conf,
            "must_human_review": p >= 0.05,   # 非有意は人間判断フラグ
            "review_reason":     "p≥0.05: 統計的有意性が低いため人間の判断が必要" if p >= 0.05 else "",
            "reasoning":         f"イベント後にr={r:+.3f}の変化（ダミー変数との相関）",
            "r":                 round(float(r), 3),
            "p":                 round(float(p), 4),
        })
        flag = "⚠" if p >= 0.05 else "✅"
        print(f"   {flag} {col:<22} r={r:+.3f}  p={p:.4f}  [{conf}]")

    print(f"   → イベント起点エッジ: {len(event_edges)}件")

    # ── STEP D: LLMによる因果推論（KPI間のエッジ）──────────────
    if args.no_llm:
        print("\n📌 --no-llm モード: 全KPI間ペアを⚠️フラグとして出力します")
        kpi_edges = pairs_to_edges_fallback(pairs)
    else:
        kpi_edges = query_llm_causality(
            pairs, args.context, period, args.chunk, args.interval
        )
        if not kpi_edges:
            print("⚠️ LLMからエッジを取得できませんでした。--no-llm で再実行してください。")
            sys.exit(0)

    # イベントエッジ（統計）＋ KPI間エッジ（LLM）を結合
    edges = event_edges + kpi_edges
    print(f"\n📎 エッジ統合: イベント起点{len(event_edges)}件 ＋ KPI間{len(kpi_edges)}件 = 計{len(edges)}件")

    # ── STEP E: 相関係数をエッジに付与（未付与分のみ）──────────────
    print("\n📐 KPI間エッジに相関係数を計算・付与中...")
    edges = enrich_edges_with_corr(edges, df, event_name, event_index)

    # ── STEP F: グラフ出力 ──────────────────────────────────
    build_graph(edges, event_name, args.output)
