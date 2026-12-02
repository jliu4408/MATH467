# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Builds NLP_report_addon.docx (style copied from the MLP section of the report:
Times New Roman, plain headings, '-' bullets, simple grid tables, centred figures)."""
# Import modules for reading results and writing the Word document
import json
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# Load the saved results produced by run_all.py
H = Path(__file__).parent
res = json.load(open(H / "results/results.json"))
W = pd.read_csv(H / "results/weights.csv", index_col=0)
ST = pd.read_csv(H / "results/portfolio_stats.csv", index_col=0)
v = res["validation"]; oos = res["out_of_sample"]

# Create the document with US letter pages and 1-inch margins
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for a in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, a, Inches(1))
# Match the MLP section's formatting: Times New Roman, plain unbolded headings, single spacing
FONT = "Times New Roman"
def style(name, size, before, after, keep=False):
    s = doc.styles[name]; s.font.name = FONT; s.font.size = Pt(size)
    s.font.bold = False; s.font.italic = False; s.font.color.rgb = None
    s.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    for k in ("w:ascii", "w:hAnsi", "w:cs"): s.element.rPr.rFonts.set(qn(k), FONT)
    s.paragraph_format.space_before = Pt(before); s.paragraph_format.space_after = Pt(after)
    s.paragraph_format.keep_with_next = keep
style("Normal", 12, 0, 6); style("Title", 16, 0, 12, True); style("Heading 1", 14, 12, 4, True)
doc.styles["Normal"].paragraph_format.line_spacing = 1.0
# Remove the default underline border from the title
for b in doc.styles["Title"].element.findall(".//" + qn("w:pBdr")): b.getparent().remove(b)

# Define small helpers for paragraphs, bullets, equations, figures and bordered tables
def P(text="", align=None, italic=False, size=None, indent=False):
    p = doc.add_paragraph(); r = p.add_run(text); r.italic = italic
    if size: r.font.size = Pt(size)
    if align: p.alignment = align
    if indent: p.paragraph_format.first_line_indent = Inches(0.5)
    return p
def bullet(text):
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.first_line_indent = Inches(-0.2); p.paragraph_format.space_after = Pt(3)
    p.add_run("-  " + text)
def eq(text):
    return P(text, WD_ALIGN_PARAGRAPH.CENTER, italic=True)
def fig(name, w, caption):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(H / "figures" / name), width=Inches(w))
    c = P(caption, WD_ALIGN_PARAGRAPH.CENTER, size=10)
def table(rows, widths):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
    t.autofit = False
    tblPr = t._tbl.tblPr
    bd = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement("w:" + e)
        for k, val in (("w:val", "single"), ("w:sz", "6"), ("w:space", "0"), ("w:color", "000000")): x.set(qn(k), val)
        bd.append(x)
    tblPr.append(bd)
    for j, w in enumerate(widths): t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j]); c.text = ""
            par = c.paragraphs[0]; par.paragraph_format.space_after = Pt(2)
            par.paragraph_format.space_before = Pt(2); par.add_run(val)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
pc = lambda x: f"{100*x:.1f}%"

# Write the title and the Method section (problem statement and KKT/convexity theory)
doc.add_paragraph("Nonlinear Programming Model – Minimum-Variance Portfolio (Markowitz)", style="Title")

doc.add_paragraph("Method", style="Heading 1")
P("The goal of this model is to account for the fact that stocks move together, so portfolio risk is not "
  "the sum of the individual risks. Risk is measured by the portfolio variance wᵀQw, where Q is the "
  "covariance matrix of returns. Because this is a quadratic function of the weights, the problem is "
  "nonlinear. We minimize the variance subject to a target expected return and the capital constraints "
  "from the project assumptions (fully invested, no borrowing or shorting):")
eq("minimize  ½ wᵀQw     subject to  1ᵀw = 1,   mᵀw ≥ R,   w ≥ 0")
P("Here w is the vector of portfolio weights, m is the vector of expected annual returns and R is the target "
  "return. Since Q is positive semidefinite, the objective is convex and all constraints are linear, so this "
  "is a convex program (Chong and Zak, Prop. 22.1). The KKT conditions (Theorem 21.1) are therefore necessary "
  "and, by Theorem 22.9, sufficient: any KKT point is a global minimizer. The Lagrangian is "
  "L(w, λ, ν, η) = ½ wᵀQw + λ(1ᵀw − 1) + ν(R − mᵀw) − ηᵀw, and the KKT "
  "conditions are Qw + λ1 − νm − η = 0, ν ≥ 0, η ≥ 0, ν(R − mᵀw) = 0 and ηᵢwᵢ = 0.")

# Write the Dataset section, describing the same data and stock selection as the MLP part
doc.add_paragraph("Dataset: Portfolio Optimization Book dataset", style="Heading 1")
P("The same S&P 500 daily price data (2015–2020) from the Portfolio Optimization Book dataset is used as in the "
  "MLP model. The same rule is used to pick 10 random stocks (stock seed 1; stocks with a complete price history "
  "in the first 60% of days): " + ", ".join(res["tickers"]) + ". Prices are converted to daily decimal returns. "
  f"The mean and covariance are estimated on the first 80% of days ({res['est_window'][0]} to {res['est_window'][1]}, "
  "i.e. the MLP training and validation sets) and annualized with 252 days. The last 20% "
  f"({res['test_window'][0]} to {res['test_window'][1]}) is the test set, as in the MLP model. "
  "The target return is R = 21.9%, halfway between the return of the minimum-variance portfolio and the highest "
  "single-stock return.", indent=True)

# Write the Algorithms section and how the hand-written solution compares to the reference solvers
doc.add_paragraph("Algorithms", style="Heading 1")
P("Two methods were implemented by hand and checked against reference solvers:")
bullet("Lagrange condition with equality constraints only (Section 20.6): one linear solve of the KKT system. "
       f"It allows shorting and gives a negative weight ({v['lagrange_equality_only_min_w (shorts allowed)']*100:.1f}%) on at least one stock, "
       "so the no-shorting inequalities are needed.")
bullet("KKT active-set method: guess which stocks are held and whether the return constraint is active. With the "
       "guess fixed, the KKT conditions become a linear system (the Lagrange condition on the held stocks). The guess "
       "is accepted when the solution also satisfies w ≥ 0, mᵀw ≥ R, ν ≥ 0 and η ≥ 0. With 10 stocks at most "
       "2 × 1023 small systems need to be checked, and because Q is positive definite the KKT point found is the "
       "unique global minimizer.")
P("The reference solvers are cvxpy (Clarabel) and scipy SLSQP. The hand-written solution matches cvxpy to "
  f"{v['max|w_hand - w_cvxpy|']:.0e} and SLSQP to {v['max|w_hand - w_slsqp|']:.0e} in the weights. "
  "All KKT conditions hold to machine precision (ν = %.3f > 0, so the return constraint is active)." % res["multipliers"]["nu"])

# Write the Graphs section with the efficient frontier
doc.add_paragraph("Graphs", style="Heading 1")
P("The efficient frontier shows the minimum variance for each target return. The long-only frontier lies below the "
  "frontier where short-selling is allowed, which is the cost of the no-shorting constraint. The maximum-Sharpe "
  "portfolio (risk-free rate 0) is very close to the target-return portfolio.")
fig("fig1_efficient_frontier.png", 5.2, "Figure 1. Efficient frontier with the optimal portfolios")

# Write the Results section with the in-sample table of returns, risk and main weights
doc.add_paragraph("Results", style="Heading 1")
P("Only 4 of the 10 stocks receive weight in the target-return portfolio.")
names = ["Min-variance", "Target-return", "Max-Sharpe", "Equal-weight"]
rows = [["Portfolio", "Return", "Volatility", "Sharpe", "Main weights"]]
main = {n: ", ".join(f"{t} {pc(x)}" for t, x in W[n].sort_values(ascending=False).items() if x > 0.05) if n != "Equal-weight" else "10% each" for n in names}
for n in names:
    rows.append([n, pc(ST.loc[n, "exp_return"]), pc(ST.loc[n, "volatility"]), f"{ST.loc[n,'sharpe']:.2f}", main[n]])
table(rows, [1.3, 0.8, 0.9, 0.7, 2.8])
P("Return, volatility and Sharpe ratio are annualized in-sample values.", size=10)

# Add the out-of-sample table and backtest figure, then the discussion
P("Buying the portfolios on the first test day and holding (no rebalancing) gives the following test results:")
rows = [["Portfolio", "Total return", "Ann. volatility", "Sharpe", "Max drawdown"]]
keys = list(oos.keys())
for n, k in zip(names, [keys[1], keys[0], keys[2], keys[3]]):
    o = oos[k]; rows.append([n, pc(o["total_return"]), pc(o["ann_vol"]), f"{o['sharpe']:.2f}", pc(o["max_drawdown"])])
table(rows, [1.5, 1.2, 1.3, 0.8, 1.2])
fig("fig3_backtest.png", 4.8, "Figure 2. Value of $1 invested over the test window (buy-and-hold)")
P(f"The model works as intended in-sample: increasing the target return from {pc(res['R_minvar'])} to 21.9% raises "
  f"the volatility only from {pc(ST.loc['Min-variance','volatility'])} to {pc(ST.loc['Target-return','volatility'])}, "
  "and the Sharpe ratio improves from about 1.0 to 1.56. Out of sample, the high expected returns did not "
  "materialize (all test returns are close to 0 because the test window contains the March 2020 crash), so the "
  "in-sample Sharpe ratios of about 1.5 fall to about 0.18. The optimized portfolios still had a smaller "
  "drawdown and a higher Sharpe ratio than the equal-weight portfolio, with the minimum-variance portfolio "
  "having the lowest volatility. Mean returns are estimated very noisily, which is why the optimizer concentrates in a few "
  "stocks; this is a known weakness of mean-variance optimization. Unlike the MLP, the model needs no hyperparameter tuning, "
  "and the solution is a certified global optimum.", indent=True)
# Load the runtime benchmark produced by benchmark_runtime.py
rt = json.load(open(H / "results/runtime.json"))
ms = rt["median_ms"]
n_zero = rt["n"] - rt["support_size"]

# Write the Algorithm Analysis section, proving why the KKT active-set method returns the global minimizer
doc.add_paragraph("Algorithm Analysis", style="Heading 1")
P("The KKT active-set method is justified by the theory in Chapters 20–22 of Chong and Zak in four steps:")
bullet("A solution exists: the feasible set is closed and bounded (part of the simplex) and nonempty because R is below "
       "the largest stock return, and the objective is continuous, so a minimizer w* exists.")
bullet("KKT is necessary at w*: Theorem 21.1 requires w* to be a regular point (Definition 21.2). At w* the active "
       f"constraints are 1ᵀw = 1, mᵀw = R and wᵢ = 0 for the {n_zero} stocks not held, which gives {rt['n_active_constraints']} "
       "constraint gradients in R¹⁰. These are linearly independent (checked numerically: full rank), so w* is regular "
       "and KKT multipliers λ, ν ≥ 0, η ≥ 0 exist. Therefore exactly one guess of the active set (the true one) "
       "is guaranteed to stop.")
bullet("Each guess is a Section 20.6 problem: once the held stocks S are fixed, the problem becomes minimizing "
       "½ w_SᵀQ_SS w_S subject to linear equality constraints. Because Q_SS is positive definite and the constraint "
       "matrix has full rank, Section 20.6 shows it has the unique Lagrange solution "
       "w = Q⁻¹Aᵀ(AQ⁻¹Aᵀ)⁻¹b (Theorem 20.3), which the code computes as one linear solve.")
bullet("KKT is sufficient: Q is positive definite (smallest eigenvalue %.4f), so the objective is convex by "
       "Proposition 22.1 and strictly convex, and the constraints are linear, so the feasible set is convex. By Theorem 22.9 "
       "any accepted guess is a global minimizer, by Theorem 22.6 there are no other local minima, and strict "
       "convexity makes w* unique. The method therefore cannot stop at a wrong answer." % rt["min_eig_Q"])
P("Complexity: each of the n stocks is either held or not, and the return constraint is either active or not, "
  "so the worst case is 2(2ⁿ − 1) guesses, each costing one linear solve of size at most n + 2, i.e. O(2ⁿ n³). "
  f"The search checks small supports first and stops at the first valid guess, so for our problem it checked "
  f"{rt['guesses_checked']} of the {rt['worst_case_guesses']} possible guesses (the solution holds {rt['support_size']} stocks).", indent=True)

# Add the runtime table for the 10-stock problem, comparing every solver
P(f"Runtime was measured with benchmark_runtime.py on an {rt['machine']['cpu']} (Python {rt['machine']['python']}), "
  f"taking the median of {rt['repeats']} runs:")
rows = [["Method", "Median time", "Result"]]
rows.append(["Lagrange (equality only)", f"{ms['Lagrange (equality only)']:.3f} ms", "Allows shorting, not feasible"])
rows.append(["KKT active-set (ours)", f"{ms['KKT active-set (hand-written)']:.2f} ms", "Exact global minimizer"])
rows.append(["cvxpy (Clarabel)", f"{ms['cvxpy / Clarabel']:.2f} ms", f"Matches ours to {v['max|w_hand - w_cvxpy|']:.0e}"])
rows.append(["scipy SLSQP", f"{ms['scipy SLSQP']:.2f} ms", f"Matches ours to {v['max|w_hand - w_slsqp|']:.0e}"])
table(rows, [2.0, 1.3, 3.2])
P(f"The measured time agrees with the operation count: {rt['guesses_checked']} guesses × {rt['ms_per_guess']:.4f} ms per "
  f"linear solve ≈ {rt['guesses_checked']*rt['ms_per_guess']:.1f} ms, close to the measured "
  f"{ms['KKT active-set (hand-written)']:.1f} ms. The whole run_all.py script (all portfolios, a 70-point efficient frontier, "
  f"the maximum-Sharpe search, the backtest and all figures) runs in {rt['pipeline_seconds']:.1f} seconds.", indent=True)

# Add the scaling table and figure, showing the exponential growth predicted by the complexity analysis
P("To check the complexity, the same problem was solved with more stocks (same data, same selection rule):")
rows = [["Stocks n", "Guesses checked", "Worst case", "Stocks held", "KKT time", "cvxpy time"]]
for s in rt["scaling"]:
    rows.append([str(s["n"]), f"{s['guesses']:,}", f"{s['worst_case_guesses']:,}", str(s["support"]),
                 f"{s['kkt_ms']:.1f} ms", f"{s['cvxpy_ms']:.1f} ms"])
table(rows, [0.9, 1.3, 1.1, 1.1, 1.0, 1.1])
fig("fig5_runtime_scaling.png", 5.0, "Figure 3. Median solve time against the number of stocks (log scale)")
P(f"The runtime grows by about {rt['growth_factor_per_stock']:.1f}× per added stock, matching the 2ⁿ term in the analysis. "
  "It is not perfectly smooth because the search stops as soon as it reaches the true support, so a portfolio that "
  "holds more stocks takes longer (for example n = 14 holds 9 stocks and is slower than n = 16, which holds 7). "
  "For our 10 stocks the method takes a few milliseconds, which is slower than cvxpy (about 4×) and SLSQP but gives an "
  "exact answer with a proof of optimality. The cvxpy interior-point solver stays at about 1.5 ms because its cost "
  "grows polynomially, so for hundreds of stocks an interior-point or iterative method should be used instead.", indent=True)

# Save the document
doc.save(H / "NLP_report_addon.docx")
