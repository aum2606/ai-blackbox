import type { SummaryOut } from "./types";

const WIDTH = 520;
const LABEL = 150;
const ROW = 32;
const VALUE = 70;

// Change in the metric against the corrupt baseline (the zero line). The table repeats the numbers.
export function EffectChart({ summary }: { summary: SummaryOut }) {
  const rows = [
    { name: "Patch", value: summary.delta_patch, range: null },
    { name: "Sham patch (max |Δ|)", value: summary.sham_delta_max_abs, range: null },
    { name: "Random site", value: summary.random_site.mean, range: summary.random_site },
  ];
  const gap = summary.m_clean - summary.m_corrupt;
  const extent = [0, gap, ...rows.map((r) => r.value), summary.random_site.min, summary.random_site.max];
  const low = Math.min(...extent);
  const high = Math.max(...extent);
  const scale = (v: number) => LABEL + ((v - low) / (high - low || 1)) * (WIDTH - LABEL - VALUE);
  const height = rows.length * ROW + 24;
  const label = rows.map((r) => `${r.name} ${r.value.toFixed(3)}`).join(", ");

  return (
    <svg viewBox={`0 0 ${WIDTH} ${height}`} role="img" aria-label={`Change in the metric: ${label}`}
      style={{ width: "100%", maxWidth: WIDTH, fontSize: 13, fill: "currentColor" }}>
      {rows.map((row, i) => {
        const y = i * ROW + 8;
        const left = Math.min(scale(0), scale(row.value));
        return (
          <g key={row.name}>
            <text x={0} y={y + 13}>{row.name}</text>
            <rect x={left} y={y} height={16} width={Math.max(Math.abs(scale(row.value) - scale(0)), 1)}
              opacity={i === 0 ? 0.85 : 0.4} />
            {row.range && (
              <line x1={scale(row.range.min)} x2={scale(row.range.max)} y1={y + 8} y2={y + 8}
                stroke="currentColor" strokeWidth={2} />
            )}
            <text x={WIDTH} y={y + 13} textAnchor="end">
              {row.value >= 0 ? "+" : ""}
              {row.value.toFixed(3)}
            </text>
          </g>
        );
      })}
      <line x1={scale(0)} x2={scale(0)} y1={0} y2={height - 20} stroke="currentColor" />
      <line x1={scale(gap)} x2={scale(gap)} y1={0} y2={height - 20} stroke="currentColor"
        strokeDasharray="4 3" />
      <text x={scale(0)} y={height - 4} textAnchor="middle">corrupt (0)</text>
      <text x={scale(gap)} y={height - 4} textAnchor="middle">clean</text>
    </svg>
  );
}
