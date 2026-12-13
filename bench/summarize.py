"""지연 로그(JSONL)를 구간별 p50/p95로 요약하고 예산과 비교한다.

사용: python bench/summarize.py logs/latency.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

# docs/DESIGN.md 지연 예산 (초). total은 관문 A 기준 p50 1.0s, 최종 목표 0.7s
BUDGET = {
    "eou_delay": 0.30,  # 턴 종료 판정 200ms + STT 확정 100ms
    "llm_ttft": 0.25,
    "tts_ttfb": 0.10,
    "total": 0.70,
}
GATE_A_P50 = 1.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("빈 목록")
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def summarize(records: list[dict]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in BUDGET:
        vals = [r[key] for r in records if r.get(key) is not None]
        if vals:
            out[key] = {"n": len(vals), "p50": percentile(vals, 50), "p95": percentile(vals, 95)}
    return out


def main(path: str) -> int:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
    # 맞장구·끼어들기 기록은 턴 지연이 아니므로 따로 센다. total은 실제 응답 기준이다.
    records = [r for r in rows if r.get("type", "turn") == "turn"]
    interjects = [r for r in rows if r.get("type") == "interject"]
    e2e = [r["e2e"] for r in rows if r.get("type") == "reply" and r.get("e2e") is not None]
    if not records:
        print("기록된 턴이 없습니다.")
        return 1
    summary = summarize(records)
    print(f"턴 수: {len(records)}\n")
    print(f"{'구간':<10} {'p50':>7} {'p95':>7} {'예산':>7}  판정")
    for key, s in summary.items():
        verdict = "OK" if s["p50"] <= BUDGET[key] else "초과"
        print(f"{key:<10} {s['p50']*1000:>6.0f}ms {s['p95']*1000:>5.0f}ms {BUDGET[key]*1000:>5.0f}ms  {verdict}")
    if e2e:
        # 참고값: LiveKit이 잰 발화 끝 → 응답 음성 시작. 미리 생성·합성한 겹침이 반영된다
        print(f"{'e2e':<10} {percentile(e2e, 50)*1000:>6.0f}ms {percentile(e2e, 95)*1000:>5.0f}ms  (n={len(e2e)}, 실측 참고)")
    if "total" in summary:
        passed = summary["total"]["p50"] <= GATE_A_P50
        print(f"\n관문 A (total p50 ≤ {GATE_A_P50*1000:.0f}ms, 맞장구 제외 실제 응답 기준): {'통과' if passed else '미통과'}")
    if interjects:
        acks = sum(r["kind"] == "ack" for r in interjects)
        print(f"맞장구 {acks}회, 끼어들기 {len(interjects) - acks}회 (턴 {len(records)}개 동안)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
