# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Builds NLP_report_addon.docx from results/ (run run.py and benchmark_runtime.py first).
Formatting follows the MLP section of the group report: Times New Roman, plain headings, '-' bullets, grid tables."""
# Import modules for reading results and writing the Word document
import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

# Load the results produced by run.py and benchmark_runtime.py
HERE = Path(__file__).parent
res = json.load(open(HERE / "results" / "results.json"))
rt = json.load(open(HERE / "results" / "runtime.json"))
weights = pd.read_csv(HERE / "results" / "weights.csv", index_col=0)
stats = pd.read_csv(HERE / "results" / "portfolio_stats.csv", index_col=0)
pct = lambda x: f"{100 * x:.1f}%"


# ---------------------------------------------------------------- document style
# Create the document with US letter pages and 1-inch margins
doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(section, side, Inches(1))


def set_style(name, size, before, after):
    # Set a style to plain Times New Roman with the given size and spacing
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold, s.font.italic, s.font.color.rgb = "Times New Roman", Pt(size), False, False, None
    for key in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        s.element.rPr.rFonts.set(qn(key), "Times New Roman")
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)


# Match the MLP section's formatting, and remove the default underline under the title
set_style("Normal", 12, 0, 6)
set_style("Title", 16, 0, 12)
set_style("Heading 1", 14, 12, 4)
doc.styles["Heading 1"].paragraph_format.keep_with_next = True
for border in doc.styles["Title"].element.findall(".//" + qn("w:pBdr")):
    border.getparent().remove(border)


# ---------------------------------------------------------------- helpers
def heading(text):
    # Add a section heading
    doc.add_paragraph(text, style="Heading 1")


def para(text, indent=False, size=None, center=False, italic=False):
    # Add a paragraph, optionally indented, centered, italic or in a smaller font
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.5)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def bullet(text):
    # Add a "-" bullet point like in the MLP section
    p = doc.add_paragraph()
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.5), Inches(-0.2)
    p.paragraph_format.space_after = Pt(3)
    p.add_run("-  " + text)


def figure(name, width, caption):
    # Add a centered figure with a small caption underneath
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(HERE / "figures" / name), width=Inches(width))
    para(caption, size=10, center=True)


def table(rows, widths):
    # Add a table with thin black borders and the given column widths (in inches)
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style, t.autofit = "Table Grid", False
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement("w:" + edge)
        for key, val in (("w:val", "single"), ("w:sz", "6"), ("w:space", "0"), ("w:color", "000000")):
            e.set(qn(key), val)
        borders.append(e)
    t._tbl.tblPr.append(borders)
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Inches(widths[j])
            cell.text = text
            cell.paragraphs[0].paragraph_format.space_after = Pt(2)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


# ---------------------------------------------------------------- content
# Write the title and the Method section: the model, its symbols, and why it is convex
doc.add_paragraph("Nonlinear Programming Model – Maximum Return Under a Volatility Threshold", style="Title")
heading("Method")
para("Stocks move together, so the risk of a portfolio is not the sum of the risks of its stocks. This model measures "
     "risk with the portfolio variance xᵀQx, where Q is the covariance matrix of the stock returns, so that it captures "
     "how stocks move together. We maximize the expected return mᵀx while keeping the portfolio volatility below a threshold σ, "
     "with the capital constraints from the project assumptions (fully invested, no borrowing or shorting). In the "
     "form used by Chong and Zak (minimize f subject to h(x) = 0 and g(x) ≤ 0):")
para("minimize  f(x) = −mᵀx", center=True, italic=True)
para("subject to  h(x) = 1ᵀx − 1 = 0,   g₁(x) = xᵀQx − σ² ≤ 0,   gᵢ₊₁(x) = −xᵢ ≤ 0  (i = 1, …, n)", center=True, italic=True)
para(f"Here x is the vector of portfolio weights for the n = 10 stocks, m is the vector of expected yearly returns, and "
     f"σ = {pct(res['sigma'])} is the volatility threshold (the most yearly volatility allowed). The constraint g₁ is quadratic, so the problem is "
     "nonlinear. The objective f is linear and Q is positive semidefinite, so g₁ is convex (Proposition 22.1) and the "
     "feasible set is convex. Therefore this is a convex optimization problem, and by Theorem 22.9 any point satisfying "
     "the Karush-Kuhn-Tucker (KKT) conditions is a global minimizer of f, that is, the portfolio with the highest "
     "expected return under the volatility threshold. With Lagrange multiplier λ for h and KKT multipliers μ = (μ₁, …, μₙ₊₁) for g, "
     "the KKT conditions (Theorem 21.1) are μ ≥ 0, Df(x) + λDh(x) + μᵀDg(x) = 0ᵀ and μᵀg(x) = 0, which here read")
para("−m + λ1 + 2μ₁Qx − (μ₂, …, μₙ₊₁) = 0,    μ₁(xᵀQx − σ²) = 0,    μᵢ₊₁xᵢ = 0.", center=True, italic=True)

# Write the Dataset section, describing the same data and stock selection as the MLP part
heading("Dataset: Portfolio Optimization Book dataset")
para("The same S&P 500 daily price data (2015–2020) from the Portfolio Optimization Book dataset is used as in the "
     "MLP model, with the same rule to pick 10 random stocks (stock seed 1): " + ", ".join(res["tickers"]) + ". "
     "Prices are converted to daily returns. The expected returns m and the covariance matrix Q are estimated on the "
     f"first 80% of days ({res['train_period'][0]} to {res['train_period'][1]}, the MLP training and validation sets) "
     f"and converted to yearly values with 252 trading days. The last 20% ({res['test_period'][0]} to "
     f"{res['test_period'][1]}) is the test set, as in the MLP model.", indent=True)

# Write the Algorithm section, explaining the KKT active-set method step by step
heading("Algorithm")
para("The KKT conditions are hard to solve directly only because we do not know the active set J(x) (Definition 21.1), "
     "that is, which stocks get zero weight. The algorithm guesses the active set and checks the guess:")
bullet("If the highest-return stock alone is within the volatility threshold, holding only that stock is optimal (g₁ inactive, μ₁ = 0).")
bullet("Otherwise the volatility threshold is active. For each set S of stocks to hold (smallest sets first), set xᵢ = 0 for the "
       "other stocks and solve the Lagrange condition (Theorem 20.3) with the two equality constraints h(x) = 0 and "
       "g₁(x) = 0. This has a closed-form solution: start from the minimum-variance mix of the stocks in S and tilt "
       "it toward the higher-return stocks until the variance reaches σ².")
bullet("Compute μ₂, …, μₙ₊₁ from the KKT stationarity equation, and accept the guess if x ≥ 0 and μ ≥ 0 (μᵢ₊₁ ≥ 0 "
       "means adding stock i would not increase the return). Then all KKT conditions hold, so x is the global minimizer.")
para(f"The solution was checked against the cvxpy solver; the weights agree to {res['max_diff_vs_cvxpy']:.0e}. The volatility-threshold "
     f"multiplier is μ₁ = {res['multipliers']['mu'][0]:.3f} > 0, so the threshold is active.")

# Write the Results section with the efficient frontier, the weights table, and the comparison with equal weighting
heading("Results")
held = weights["Our portfolio"][weights["Our portfolio"] > 1e-6].sort_values(ascending=False)
para(f"With a {pct(res['sigma'])} volatility threshold, the optimal portfolio holds only {len(held)} of the 10 stocks: "
     + ", ".join(f"{t} {pct(x)}" for t, x in held.items()) + ". Figure 1 shows the efficient frontier, the highest "
     "expected return for each level of risk.")
figure("fig1_efficient_frontier.png", 5.0, "Figure 1. Efficient frontier and the optimal portfolio under the volatility threshold")
bt = res["backtest"]
rows = [["Portfolio", "Expected return", "Volatility", "Test total return", "Test max drawdown"]]
for name in ["Our portfolio", "Equal-weight"]:
    rows.append([name, pct(stats.loc[name, "exp_return"]), pct(stats.loc[name, "volatility"]),
                 pct(bt[name]["total_return"]), pct(bt[name]["max_drawdown"])])
table(rows, [1.4, 1.2, 1.0, 1.4, 1.5])
para("Expected return and volatility are in-sample yearly values; test values are buy-and-hold over the test set.", size=10)
para(f"In-sample, the model reaches {pct(res['return'])} expected return at {pct(res['volatility'])} volatility, "
     f"compared with {pct(stats.loc['Equal-weight', 'exp_return'])} for the equal-weight portfolio at similar risk. "
     "Out of sample, the test set includes the March 2020 crash, so both portfolios end close to 0%. The optimized "
     f"portfolio still had a smaller worst drop ({pct(bt['Our portfolio']['max_drawdown'])} against "
     f"{pct(bt['Equal-weight']['max_drawdown'])}). Expected returns estimated from history are noisy, which is why the "
     "model puts most of its weight on the stock with the highest past return (VRSN); this is a known weakness of "
     "mean-variance models.", indent=True)

# Write the Algorithm Analysis section: why the method is correct, its complexity, and the measured runtime
heading("Algorithm Analysis")
para("The method is justified by Chapters 20–22 of Chong and Zak:")
bullet("KKT is necessary: Theorem 21.1 applies at a regular point (Definition 21.2). At the solution the active "
       f"constraints give {rt['n_active_constraints']} gradients (Dh = 1ᵀ, Dg₁ = 2xᵀQ and −eᵢᵀ for each stock not held), which were checked "
       "to be linearly independent, so KKT multipliers exist and the correct guess passes all the checks.")
bullet(f"KKT is sufficient: Q is positive definite (smallest eigenvalue {rt['min_eig_Q']:.4f}), so the problem is "
       "convex and, by Theorem 22.9, any accepted guess is a global minimizer of f; by Theorem 22.6 there are no other "
       "local minimizers. Because the risk constraint g₁(x) ≤ 0 describes a strictly convex region (an ellipsoid), the "
       "minimizer is unique.")
para(f"Complexity: each stock is either held or not, so there are at most 2ⁿ guesses, each one costing a linear solve "
     f"of size at most n, i.e. O(2ⁿn³). For our problem the method checked {rt['guesses_checked']} of the "
     f"{rt['worst_case_guesses']} possible guesses, because the solution holds only {rt['stocks_held']} stocks and "
     "smaller sets are tried first.", indent=True)
para(f"Runtime was measured with benchmark_runtime.py on an {rt['machine']['cpu']} (median of {rt['repeats']} runs). "
     f"Our solver takes {rt['ours_ms']:.2f} ms and cvxpy takes {rt['cvxpy_ms']:.2f} ms. The time agrees with the "
     f"operation count: {rt['guesses_checked']} guesses × {rt['per_guess_ms']:.4f} ms per guess ≈ "
     f"{rt['guesses_checked'] * rt['per_guess_ms']:.1f} ms. The whole run.py program runs in "
     f"{rt['pipeline_seconds']:.1f} seconds.", indent=True)
rows = [["Stocks", "Guesses checked", "Worst case", "Stocks held", "Our solver", "cvxpy"]]
for s in rt["scaling"]:
    rows.append([str(s["n"]), f"{s['guesses']:,}", f"{s['worst_case_guesses']:,}", str(s["stocks_held"]),
                 f"{s['ours_ms']:.1f} ms", f"{s['cvxpy_ms']:.1f} ms"])
table(rows, [0.8, 1.3, 1.1, 1.1, 1.1, 1.0])
figure("fig5_runtime_scaling.png", 4.8, "Figure 2. Solve time against the number of stocks (log scale)")
para(f"The measured runtime grows by about {rt['growth_per_stock']:.1f}× per added stock, slower than the worst-case 2× "
     "because the optimal portfolios hold only 2 to 4 stocks, so the search stops after the small sets and checks only "
     "a small fraction of the worst case. If the optimal portfolio held many stocks, the full 2ⁿ cost would appear. "
     "For 10 stocks the method takes about as long as cvxpy (a few milliseconds) and gives an exact answer with a "
     "proof of optimality, but for hundreds of stocks a polynomial-time method such as the interior-point solver used "
     "by cvxpy should be used instead.", indent=True)

# Save the document
doc.save(HERE / "NLP_report_addon.docx")
print("Saved NLP_report_addon.docx")
