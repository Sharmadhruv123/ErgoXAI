import React from 'react';

export default function ConfusionMatrix({ matrix, labels }) {
  if (!matrix || !Array.isArray(matrix) || matrix.length === 0) {
    return <div className="empty-state">Not evaluated yet. Train model on prepared splits to view matrix.</div>;
  }

  const maxVal = Math.max(1, ...matrix.flat());
  const totalSamples = matrix.flat().reduce((acc, v) => acc + v, 0);
  const shortLabel = (lbl) => lbl.replaceAll('_', ' ');

  return (
    <div>
      <div className="table-wrap">
        <table className="cm-table">
          <thead>
            <tr>
              <th>True \ Pred</th>
              {labels.map((lbl) => (
                <th key={lbl}>{shortLabel(lbl)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => (
              <tr key={labels[rIdx] || rIdx}>
                <th style={{ textAlign: 'left' }}>{shortLabel(labels[rIdx] || String(rIdx))}</th>
                {row.map((val, cIdx) => {
                  const intensity = val / maxVal;
                  const bg =
                    rIdx === cIdx
                      ? `rgba(37, 99, 235, ${0.14 + intensity * 0.62})`
                      : val > 0
                        ? `rgba(220, 38, 38, ${0.12 + intensity * 0.48})`
                        : 'transparent';
                  return (
                    <td
                      key={cIdx}
                      className="mono"
                      style={{
                        backgroundColor: bg,
                        fontWeight: rIdx === cIdx ? 700 : 400,
                        color: rIdx === cIdx && intensity > 0.65 ? '#ffffff' : 'inherit',
                      }}
                    >
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="card-subtitle" style={{ marginTop: 8, textAlign: 'right' }}>
        Total test samples: <span className="mono">{totalSamples}</span>
      </div>
    </div>
  );
}
