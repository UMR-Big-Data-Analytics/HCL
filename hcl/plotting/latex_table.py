from typing import Literal

import pandas as pd


def latex_escape(value: str) -> str:
    return (
        value.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("~", "\\textasciitilde{}")
    )


def _render_label(value: str) -> str:
    """Escape *value* unless it already carries inline math, which must reach LaTeX verbatim."""
    return value if "$" in value else latex_escape(value)


def style_top3_latex(
    table: pd.DataFrame,
    *,
    std_table: pd.DataFrame | None = None,
    mean_index: str | None = "Mean",
    rank_within: Literal["row", "column"] = "row",
    index_name: str = "Dataset",
    std_mode: Literal["inline", "none"] = "inline",
    emphasized_columns: dict[str, str] | None = None,
    excluded_rank_columns: set[str] | None = None,
    emphasized_column_cells: dict[str, str] | None = None,
    emphasized_rows: dict[str, str] | None = None,
    excluded_rank_rows: set[str] | None = None,
    emphasized_row_cells: dict[str, str] | None = None,
) -> str:
    """Render *table* as a LaTeX booktabs table with the top-3 values highlighted.

    - 1st: bold + solid underline (``\\uline``)
    - 2nd: bold + dashed underline (``\\dashuline``)
    - 3rd: bold + dotted underline (``\\dotuline``)

    If *std_table* is provided, *std_mode* controls whether each cell is rendered as
    ``mean ± std`` (``inline``) or just the mean (``none``). Ranking is always based on
    the mean values in *table*.

    *rank_within* selects whether the top-3 are picked across each row (the default,
    for tables whose columns are the compared algorithms) or down each column (for
    the transposed layout). A *mean_index* row never contributes to column ranks.

    If *mean_index* is given and a row with that label exists, it is rendered as
    ``\\textbf{Mean}`` and preceded by a ``\\midrule``.
    """
    if std_mode not in {"inline", "none"}:
        msg = f"Unsupported std_mode: {std_mode}"
        raise ValueError(msg)

    algorithm_columns = list(table.columns)
    emphasized_columns = emphasized_columns or {}
    excluded_rank_columns = excluded_rank_columns or set()
    emphasized_column_cells = emphasized_column_cells or {}
    emphasized_rows = emphasized_rows or {}
    excluded_rank_rows = excluded_rank_rows or set()
    emphasized_row_cells = emphasized_row_cells or {}

    formatted = table.copy().astype(object)
    for col in algorithm_columns:
        for idx in table.index:
            mean_val = table.loc[idx, col]
            if std_table is not None and std_mode == "inline":
                std_val = std_table.loc[idx, col]
                formatted.loc[idx, col] = f"{mean_val:.3f} $\\pm$ {std_val:.3f}"
            else:
                formatted.loc[idx, col] = f"{mean_val:.3f}"
            cell_template = emphasized_column_cells.get(str(col)) or emphasized_row_cells.get(str(idx))
            if cell_template is not None:
                formatted.loc[idx, col] = cell_template.format(value=formatted.loc[idx, col])

    if rank_within == "row":
        ranked_columns = [col for col in algorithm_columns if col not in excluded_rank_columns]
        basis = table.drop(index=list(excluded_rank_rows & set(table.index)))
        ranks = basis[ranked_columns].rank(axis=1, ascending=False, method="min")
    else:
        dropped = set(excluded_rank_rows)
        if mean_index in table.index:
            dropped.add(mean_index)
        basis = table.drop(index=list(dropped & set(table.index)))
        ranked_columns = [col for col in algorithm_columns if col not in excluded_rank_columns]
        ranks = basis[ranked_columns].rank(axis=0, ascending=False, method="min")

    underlines = {1: "uline", 2: "dashuline", 3: "dotuline"}
    for idx in ranks.index:
        for col in ranked_columns:
            command = underlines.get(int(ranks.loc[idx, col]))
            if command is not None:
                formatted.loc[idx, col] = f"\\textbf{{\\{command}{{{formatted.loc[idx, col]}}}}}"

    formatted.columns = [emphasized_columns.get(str(col), _render_label(str(col))) for col in formatted.columns]
    formatted.index = [emphasized_rows.get(str(idx), _render_label(str(idx))) for idx in formatted.index]

    if mean_index is not None:
        escaped_mean = latex_escape(mean_index)
        if escaped_mean in formatted.index:
            formatted.rename(index={escaped_mean: r"\textbf{Mean}"}, inplace=True)

    formatted.index.name = index_name
    latex = formatted.to_latex(escape=False, float_format=None)

    if mean_index is not None:
        latex = latex.replace("\n\\textbf{Mean} &", "\n\\midrule\n\\textbf{Mean} &", 1)

    return latex


TOP3_STYLES = (r"\textbf{{\uline{{{}}}}}", r"\textbf{{\dashuline{{{}}}}}", r"\textbf{{\dotuline{{{}}}}}")


def grouped_top3_latex(
    tables: dict[str, pd.DataFrame],
    *,
    index_name: str = "Dataset",
    mean_index: str = "Mean",
    unranked: tuple[str, ...] = (),
) -> str:
    """One table with a column group per algorithm and the top-3 values marked per row and metric.

    Columns in *unranked* are shown after a double rule in grey and never take part in the ranking.
    """
    metric_labels = list(tables)
    rounded = {label: table.round(3) for label, table in tables.items()}
    first = rounded[metric_labels[0]]
    algorithms = list(first.columns)
    n_metrics = len(metric_labels)
    lines = [
        r"\begin{tabular}{l"
        + "".join(("||" if a in unranked else "|" if i else "") + "c" * n_metrics for i, a in enumerate(algorithms))
        + "}",
        r"\toprule",
        " & "
        + " & ".join(rf"\multicolumn{{{n_metrics}}}{{c}}{{{_render_label(str(a))}}}" for a in algorithms)
        + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + n_metrics * i}-{1 + n_metrics * (i + 1)}}}" for i in range(len(algorithms))),
        f"{index_name} & " + " & ".join([" & ".join(metric_labels)] * len(algorithms)) + r" \\",
        r"\midrule",
    ]
    for row in first.index:
        if row == mean_index:
            lines.append(r"\midrule")
        top3 = {
            label: rounded[label].loc[row].drop(list(unranked), errors="ignore").drop_duplicates().nlargest(3).tolist()
            for label in metric_labels
        }
        cells = []
        for algorithm in algorithms:
            for label in metric_labels:
                value = rounded[label].loc[row, algorithm] + 0.0
                cell = f"{value:.3f}".replace("0.", ".", 1).replace("-.000", ".000")
                if algorithm in unranked:
                    cells.append(rf"\textcolor{{gray}}{{{cell}}}")
                    continue
                rank = top3[label].index(value) if value in top3[label] else None
                cells.append(TOP3_STYLES[rank].format(cell) if rank is not None else cell)
        row_label = r"\textbf{Mean}" if row == mean_index else _render_label(str(row))
        lines.append(f"{row_label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)
