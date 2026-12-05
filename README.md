# Ingleton Region for Symmetric Binary Erasure Pairs (arXiv:2612.04559)

Lean 4 (`leanprover/lean4:v4.35.0-rc2`, Mathlib4 `v4.35.0-rc2`) formalization and
accompanying AMS LaTeX paper resolving Conjectures 2 and 3 and the two Section 9
stabilization problems posed by Laszlo Csirmaz and Elod P. Csirmaz in
*On the Structure and Geometry of the Ingleton Region for Pairs of Random Variables*
(arXiv:2612.04559v1, December 2, 2026, <https://arxiv.org/abs/2612.04559>).
Conjectures 1 and 4 of arXiv:2612.04559v1, concerning the eight-bead necklace
distribution, are not treated here and remain open.

## Mathematical Summary

For a finite joint probability mass function `Q` of a discrete random pair `(a, b)`,
the Ingleton region `W(a, b)` in `R^3` consists of all triples
`(I(a, b | c), I(a, b | d), I(c, d))` realized by finite auxiliary random variables
`(c, d)` jointly distributed with `(a, b)`, and its stabilization `W*(a, b)` is the
topological closure of `bigcup_{n >= 1} (1 / n) W(Q^{\otimes n})`, with natural-logarithm
lower envelopes `z_Q(x, y)` and `z*_Q(x, y)`. For the symmetric binary erasure family
`Q_p` on `{0, 1}^2` (weights `0` on `(0, 0)`, `p` on `(1, 0)` and `(0, 1)`, and `1 - 2 p`
on `(1, 1)`, for `0 < p <= 1 / 2`) and for general finite mutually deterministic pairs,
writing `eta(u) = -u log u`, `h(u) = eta(u) + eta(1 - u)`,
`F(t) = eta(t - 1 / 2) + eta(1 / 2) - eta(t)`, and
`G(alpha, beta) = h(alpha) + h(beta) - (eta(3 / 2 - alpha - beta) + eta(alpha - 1 / 2) + eta(beta - 1 / 2) + eta(1 / 2))`
for `alpha * beta <= 1 / 2` (and `0` for `alpha * beta > 1 / 2`), this repository proves:

1. **Coordinate bijection and differential geometry** (`F : [1/2, 1] -> [0, log 2]` is a
   strictly increasing, strictly concave, continuous bijection; the half-erasure surface
   `f(x, y) = G(F^{-1}(y), F^{-1}(x))` is nonneg, symmetric, continuous, decreasing,
   differentiable with strictly negative slopes on the strict curved region, strictly
   convex along coordinate slices, and non-convex on `[0, log 2]^2`).
2. **Conjecture 2** (`z_{1/2}(F(beta), F(alpha)) = G(alpha, beta)` with boundary attainment
   in `W_{1/2}` for all `alpha, beta in [1/2, 1]`, via second-order row-scaling rank
   reduction to `<= 3` auxiliary outcomes per coordinate, strict `(1 - g)`-contraction of
   Stolarsky logarithmic-mean ratio operators eliminating `3 x 3` and `3 x 2` KKT tables,
   and exact `2 x 2` classification).
3. **Four-atom rigidity and full region geometry** (every strictly reduced finite minimizer
   at `alpha, beta in (1/2, 1)` with `alpha * beta < 1/2` has binary auxiliary alphabets
   and agrees up to relabeling with the canonical four-atom distribution `W_{alpha, beta}`
   or its `(0, 1) <-> (1, 0)` dual; consequently `W_{1/2}` is the exact closed, non-convex
   epigraph of `f` over `[0, log 2]^2`).
4. **Conjecture 3, polyhedral stabilization, and unique gap maximizer** (`W*_{1/2}` is the
   polyhedron `{(x, y, z) in [0, log 2]^2 x R : z >= max(0, log 2 - x - y)}`, the two-copy
   midpoint `((log 2)/2, (log 2)/2, 0)` lies in `(1/2) W(Q_{1/2}^2) \ W_{1/2}` so
   `W_{1/2} != W*_{1/2}`, and `z_{1/2} - z*_{1/2}` attains its unique global maximum on
   `[0, log 2]^2` at `((log 2)/2, (log 2)/2)` with `alpha_* in (6469/10000, 647/1000)` and
   `z_{1/2}((log 2)/2, (log 2)/2) in (63/1000, 631/10000)`).
5. **Section 9 stabilization dichotomy, Claim 6, and high-`p` strict non-stabilization**
   (`W(Q) = W*(Q) <-> H(a) = 0` for every finite mutually deterministic pair `Q`;
   `z_p = z*_p = 0` on `[0, r_p]^2` for `0 < p <= 1/4` where `r_p = I(Q_p)`; and for every
   `p in [497/1000, 1/2]`, `cl(W_p) != W*_p` with `z_p(r_p/2, r_p/2) >= 2 p G(33/50, 33/50) - h(1 - 2 p) > 3/1000`
   while `z*_p(r_p/2, r_p/2) = 0`).

## Exported Theorems

All nine exported theorems live in [`Arxiv261204559.lean`](Arxiv261204559.lean) (`8,399`
lines, `1` public Mathlib import `Mathlib.Analysis.SpecialFunctions.Pow.Deriv`, `27`
public definitions, `9` exported theorems, `299` private helper declarations) and are
cross-checked against [`Challenge.lean`](Challenge.lean) via [`comparator.json`](comparator.json):

| Theorem | Line | Paper Reference |
| --- | ---: | --- |
| `Arxiv261204559.halfCoordMap_and_surface_geometry` | [`#L2343`](Arxiv261204559.lean#L2343) | Theorem 1.1 |
| `Arxiv261204559.conjecture_two_half_erasure_envelope` | [`#L6304`](Arxiv261204559.lean#L6304) | Theorem 1.2 (Conjecture 2) |
| `Arxiv261204559.half_erasure_four_atom_uniqueness` | [`#L6365`](Arxiv261204559.lean#L6365) | Theorem 1.3 |
| `Arxiv261204559.half_erasure_ingleton_region_closed_nonconvex` | [`#L6411`](Arxiv261204559.lean#L6411) | Theorem 1.4 |
| `Arxiv261204559.stabilized_half_erasure_and_conjecture_three` | [`#L7102`](Arxiv261204559.lean#L7102) | Theorem 1.5 (Claim 8 and Conjecture 3) |
| `Arxiv261204559.half_erasure_stabilization_gap_unique_max` | [`#L7546`](Arxiv261204559.lean#L7546) | Theorem 1.6 |
| `Arxiv261204559.mutually_deterministic_stabilization_dichotomy` | [`#L7700`](Arxiv261204559.lean#L7700) | Theorem 1.7 (Section 9(a)) |
| `Arxiv261204559.sym_erasure_low_p_envelope` | [`#L7787`](Arxiv261204559.lean#L7787) | Theorem 1.8 (Claim 6) |
| `Arxiv261204559.sym_erasure_high_p_non_stabilization` | [`#L8302`](Arxiv261204559.lean#L8302) | Theorem 1.9 (Section 9(b)) |

Every exported theorem depends only on the standard Lean axioms `propext`,
`Classical.choice`, and `Quot.sound`, with zero `sorry`, zero custom axioms, zero
`decide` or `native_decide`, and zero heartbeat or linter overrides.

## Repository Layout

- `Arxiv261204559.lean` -- self-contained definitions and mechanized proofs.
- `Challenge.lean` and `Solution.lean` -- statement harness and solution entry point for
  [`leanprover/comparator`](https://github.com/leanprover/comparator).
- `comparator.json` -- comparator configuration listing all nine exported theorems and
  permitted standard axioms (`enable_nanoda: true`).
- `formalization.yaml` -- Palomar `v0.4` metadata and source-to-Lean alignment manifest.
- `paper/arxiv_2612_04559.tex` and `paper/arxiv_2612_04559.pdf` -- self-contained 31-page
  AMS LaTeX exposition and compiled PDF.
- `lakefile.toml`, `lean-toolchain`, `lake-manifest.json`, `docbuild/`, `scripts/`, and
  `.github/workflows/` -- Lake build, documentation, source-hygiene, metadata-validation,
  and comparator CI infrastructure.

## Verification

```bash
lake exe cache get
lake build Arxiv261204559 Challenge Solution
python3 scripts/check-lean-sources.py Arxiv261204559.lean Solution.lean
ruby scripts/validate-formalization.rb formalization.yaml
./scripts/verify-comparator.sh
```

## Authors and License

Authored by Shubham Milind Phal and Gemini (Google DeepMind). Released under the
Apache License, Version 2.0; see [`LICENSE`](LICENSE).

## Registry

Prepared for submission via https://submit.palomar-registry.org/.
