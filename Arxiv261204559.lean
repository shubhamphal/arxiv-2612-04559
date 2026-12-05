module

public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

/-!
# Lower Envelope and Non-Stabilization of the Half-Erasure Ingleton Region

We resolve Conjectures 2 and 3 and two open problems from Section 9 of Laszlo Csirmaz and
Elod P. Csirmaz, *On the Structure and Geometry of the Ingleton Region for Pairs of Random
Variables* (`arXiv:2612.04559v1`, 2026).

For a pair `(a, b)` of finite discrete random variables with joint distribution `Q`, the Ingleton
region `W(a, b)` consists of all natural-logarithm triples `(I(a, b | c), I(a, b | d), I(c, d))`
over finite discrete extensions `(c, d)`, its lower envelope is
`z(x, y) = inf {z | (x, y, z) ∈ W(a, b)}`, and its stabilized region is
`W*(a, b) = cl (⋃_{n ≥ 1} (1 / n) W(a^n, b^n))`. For the symmetric binary erasure family
`Q_p(0, 0) = 0`, `Q_p(1, 0) = Q_p(0, 1) = p`, `Q_p(1, 1) = 1 - 2 p` and its deterministic endpoint
`Q_{1/2}`:

1. We establish the exact analytic structure of the coordinate bijection
   `F(t) = η(t - 1 / 2) + η(1 / 2) - η(t) : [1 / 2, 1] → [0, log 2]` and of the induced surface
   `f(x, y) = G(F⁻¹(y), F⁻¹(x))`, including continuity on `[0, log 2]²`, strict coordinatewise
   convexity on the positive domain `Ω = {α β < 1 / 2}`, and global non-convexity.
2. We prove Conjecture 2 in full: across all finite auxiliary alphabets of arbitrary cardinality
   and all `α, β ∈ [1 / 2, 1]`, `z_{1/2}(F(β), F(α)) = G(α, β)`, attained everywhere in `W_{1/2}`
   and realized by the explicit four-atom binary family `halfFourAtomPMF α β` whenever
   `α β ≤ 1 / 2`.
3. We prove complete four-atom rigidity of every reduced finite minimizer on `Ω` (uniquely
   `halfFourAtomPMF α β` or its `(0, 1) ↔ (1, 0)` dual `halfDualFourAtomPMF α β` up to symbol
   relabeling) and deduce the exact closed non-convex three-dimensional characterization of
   `W_{1/2}`.
4. We give a self-contained determination of `W*_{1/2}` and `z*_{1/2}(x, y) = max(0, log 2 - x - y)`
   (Claim 8), prove Conjecture 3 (`W_{1/2} ≠ W*_{1/2}`) with an explicit two-copy separation
   `((log 2) / 2, (log 2) / 2, 0) ∈ (1 / 2) W(a², b²) \ W_{1/2}`, and prove that the vertical
   stabilization gap `z_{1/2} - z*_{1/2}` on `[0, log 2]²` attains its unique strict global maximum
   at `((log 2) / 2, (log 2) / 2)` with value in `(63 / 1000, 631 / 10000)`.
5. Addressing the open problems in Section 9, we determine `W*(a, b)` for every finite mutually
   deterministic pair and prove the exact dichotomy `W(a, b) = W*(a, b) ↔ H(a) = 0`, and we prove
   that for an entire continuum of non-deterministic symmetric erasure distributions
   `p ∈ [497 / 1000, 1 / 2]` one has `cl (W_p) ⊂ W*_p` (in contrast to `W_p = W*_p` for all
   `p ∈ (0, 1 / 4]`).
-/

@[expose] public section

namespace Arxiv261204559

/-! ## Public definitions -/

/-- The single-term natural-logarithm Shannon entropy function `η(x) = -x log x`, with `η(0) = 0`.
-/
noncomputable def entropyTerm (x : ℝ) : ℝ :=
  -x * Real.log x

/-- The natural-logarithm binary entropy function `h(x) = η(x) + η(1 - x)`. -/
noncomputable def binaryEntropy (x : ℝ) : ℝ :=
  entropyTerm x + entropyTerm (1 - x)

/-- Predicate that `P : α → ℝ` is a probability mass function on a finite type `α`. -/
def IsJointPMF {α : Type*} [Fintype α] (P : α → ℝ) : Prop :=
  (∀ ω : α, 0 ≤ P ω) ∧ ∑ ω : α, P ω = 1

/-- Natural-logarithm Shannon entropy `H(P) = ∑_ω η(P(ω))` of a finite weight function. -/
noncomputable def shannonEntropy {α : Type*} [Fintype α] (P : α → ℝ) : ℝ :=
  ∑ ω : α, entropyTerm (P ω)

/-- Mutual information `I(c, d) = H(c) + H(d) - H(c, d)` of a joint distribution on `γ × δ`. -/
noncomputable def mutualInfo {γ δ : Type*} [Fintype γ] [Fintype δ] (W : γ × δ → ℝ) : ℝ :=
  shannonEntropy (fun c : γ => ∑ d : δ, W (c, d)) +
    shannonEntropy (fun d : δ => ∑ c : γ, W (c, d)) -
    shannonEntropy W

/-- Conditional mutual information `I(a, b | c) = H(a, c) + H(b, c) - H(a, b, c) - H(c)` of a joint
distribution on `α × β × γ`. -/
noncomputable def condMutualInfo {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    (T : α × β × γ → ℝ) : ℝ :=
  shannonEntropy (fun ac : α × γ => ∑ b : β, T (ac.1, b, ac.2)) +
    shannonEntropy (fun bc : β × γ => ∑ a : α, T (a, bc.1, bc.2)) -
    shannonEntropy T -
    shannonEntropy (fun c : γ => ∑ ab : α × β, T (ab.1, ab.2, c))

/-- Predicate that a four-variable distribution `P` on `α × β × γ × δ` has `(a, b)`-marginal `Q`. -/
def HasBaseMarginal {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
    (Q : α × β → ℝ) (P : α × β × γ × δ → ℝ) : Prop :=
  ∀ ab : α × β, ∑ cd : γ × δ, P (ab.1, ab.2, cd.1, cd.2) = Q ab

/-- The Ingleton triple `(I(a, b | c), I(a, b | d), I(c, d))` associated with a four-variable
joint distribution `P` on `α × β × γ × δ`. -/
noncomputable def ingletonTriple {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
    (P : α × β × γ × δ → ℝ) : ℝ × ℝ × ℝ :=
  (condMutualInfo (fun abc : α × β × γ => ∑ d : δ, P (abc.1, abc.2.1, abc.2.2, d)),
   condMutualInfo (fun abd : α × β × δ => ∑ c : γ, P (abd.1, abd.2.1, c, abd.2.2)),
   mutualInfo (fun cd : γ × δ => ∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2)))

/-- The Ingleton region `W(a, b)` of a finite joint distribution `Q` on `α × β`, consisting of all
triples `(I(a, b | c), I(a, b | d), I(c, d))` realized by finite discrete random variables `(c, d)`
jointly distributed with `(a, b)`. -/
def ingletonRegion {α β : Type} [Fintype α] [Fintype β] (Q : α × β → ℝ) : Set (ℝ × ℝ × ℝ) :=
  {t : ℝ × ℝ × ℝ |
    ∃ (γ δ : Type) (_ : Fintype γ) (_ : Fintype δ) (P : α × β × γ × δ → ℝ),
      IsJointPMF P ∧ HasBaseMarginal Q P ∧ ingletonTriple P = t}

/-- Uniform coordinate scaling `(x, y, z) ↦ (s x, s y, s z)` on `ℝ³`. -/
def scaleTriple (s : ℝ) (t : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (s * t.1, s * t.2.1, s * t.2.2)

/-- The `n`-fold independent-copy product distribution `(a^n, b^n)` of a joint distribution `Q` on
`α × β`. -/
def iidPairPMF {α β : Type*} (Q : α × β → ℝ) (n : ℕ) : (Fin n → α) × (Fin n → β) → ℝ :=
  fun ab => ∏ i : Fin n, Q (ab.1 i, ab.2 i)

/-- The stabilized Ingleton region `W*(a, b) = cl (⋃_{n ≥ 1} (1 / n) W(a^n, b^n))` of a finite
joint distribution `Q` on `α × β`. -/
def stabilizedIngletonRegion {α β : Type} [Fintype α] [Fintype β]
    (Q : α × β → ℝ) : Set (ℝ × ℝ × ℝ) :=
  closure (⋃ (n : ℕ) (_ : 1 ≤ n),
    (fun t : ℝ × ℝ × ℝ => ((n : ℝ)⁻¹ * t.1, (n : ℝ)⁻¹ * t.2.1, (n : ℝ)⁻¹ * t.2.2)) ''
      ingletonRegion (iidPairPMF Q n))

/-- The lower envelope `z(x, y) = inf {z | (x, y, z) ∈ W(a, b)}` of the Ingleton region of `Q`. -/
noncomputable def lowerEnvelope {α β : Type} [Fintype α] [Fintype β]
    (Q : α × β → ℝ) (x y : ℝ) : ℝ :=
  sInf {z : ℝ | (x, y, z) ∈ ingletonRegion Q}

/-- The lower envelope `z*(x, y) = inf {z | (x, y, z) ∈ W*(a, b)}` of the stabilized Ingleton
region of `Q`. -/
noncomputable def stabilizedLowerEnvelope {α β : Type} [Fintype α] [Fintype β]
    (Q : α × β → ℝ) (x y : ℝ) : ℝ :=
  sInf {z : ℝ | (x, y, z) ∈ stabilizedIngletonRegion Q}

/-- The symmetric binary erasure distribution on `{0, 1} × {0, 1}` with parameter `p`, assigning
mass `0` to `(0, 0)`, mass `p` to `(1, 0)` and `(0, 1)`, and mass `1 - 2 p` to `(1, 1)`. -/
def symErasurePMF (p : ℝ) (ab : Fin 2 × Fin 2) : ℝ :=
  if ab = (0, 0) then 0
  else if ab = (1, 0) then p
  else if ab = (0, 1) then p
  else 1 - 2 * p

/-- Closed-form mutual information `r_p = 2 h(p) - h(2 p) - 2 p log 2` of the symmetric binary
erasure pair with parameter `p`. -/
noncomputable def symErasureInfo (p : ℝ) : ℝ :=
  2 * binaryEntropy p - binaryEntropy (2 * p) - 2 * p * Real.log 2

/-- The symmetric binary erasure distribution at `p = 1 / 2`, supported uniformly on `(0, 1)` and
`(1, 0)`. -/
noncomputable def halfErasurePMF : Fin 2 × Fin 2 → ℝ :=
  symErasurePMF (1 / 2)

/-- The coordinate bijection `F(t) = η(t - 1 / 2) + η(1 / 2) - η(t)` mapping `[1 / 2, 1]` onto
`[0, log 2]`. -/
noncomputable def halfCoordMap (t : ℝ) : ℝ :=
  entropyTerm (t - 1 / 2) + entropyTerm (1 / 2) - entropyTerm t

/-- The inverse coordinate bijection `F⁻¹ : [0, log 2] → [1 / 2, 1]` of `halfCoordMap`. -/
noncomputable def halfCoordInv (x : ℝ) : ℝ :=
  sInf {t : ℝ | t ∈ Set.Icc (1 / 2) 1 ∧ x ≤ halfCoordMap t}

/-- The four-atom binary joint distribution on `(a, b, c, d) ∈ {0, 1}^4` with parameters `α, β`,
assigning masses `3 / 2 - α - β`, `α - 1 / 2`, `β - 1 / 2`, and `1 / 2` to `(0, 1, 0, 0)`,
`(0, 1, 0, 1)`, `(0, 1, 1, 0)`, and `(1, 0, 1, 1)`, respectively, and `0` elsewhere. -/
noncomputable def halfFourAtomPMF (α β : ℝ) (ω : Fin 2 × Fin 2 × Fin 2 × Fin 2) : ℝ :=
  if ω = (0, 1, 0, 0) then 3 / 2 - α - β
  else if ω = (0, 1, 0, 1) then α - 1 / 2
  else if ω = (0, 1, 1, 0) then β - 1 / 2
  else if ω = (1, 0, 1, 1) then 1 / 2
  else 0

/-- The `(0, 1) ↔ (1, 0)` dual four-atom binary joint distribution on `{0, 1}^4` with parameters
`α, β`, assigning masses `3 / 2 - α - β`, `α - 1 / 2`, `β - 1 / 2`, and `1 / 2` to `(1, 0, 0, 0)`,
`(1, 0, 0, 1)`, `(1, 0, 1, 0)`, and `(0, 1, 1, 1)`, respectively, and `0` elsewhere. -/
noncomputable def halfDualFourAtomPMF (α β : ℝ) (ω : Fin 2 × Fin 2 × Fin 2 × Fin 2) : ℝ :=
  if ω = (1, 0, 0, 0) then 3 / 2 - α - β
  else if ω = (1, 0, 0, 1) then α - 1 / 2
  else if ω = (1, 0, 1, 0) then β - 1 / 2
  else if ω = (0, 1, 1, 1) then 1 / 2
  else 0

/-- The explicit lower-envelope formula `G(α, β)` for `W_{1/2}` at parameters `α, β ∈ [1 / 2, 1]`,
equal to `h(α) + h(β) - (η(3 / 2 - α - β) + η(α - 1 / 2) + η(β - 1 / 2) + η(1 / 2))` when
`α β ≤ 1 / 2` and `0` otherwise. -/
noncomputable def halfEnvelopeFormula (α β : ℝ) : ℝ :=
  if α * β ≤ 1 / 2 then
    binaryEntropy α + binaryEntropy β -
      (entropyTerm (3 / 2 - α - β) + entropyTerm (α - 1 / 2) +
        entropyTerm (β - 1 / 2) + entropyTerm (1 / 2))
  else 0

/-- The explicit lower-envelope surface `f(x, y) = G(F⁻¹(y), F⁻¹(x))` of `W_{1/2}` in Cartesian
coordinates `(x, y) ∈ [0, log 2]²`. -/
noncomputable def halfEnvelopeSurface (x y : ℝ) : ℝ :=
  halfEnvelopeFormula (halfCoordInv y) (halfCoordInv x)

/-- Predicate that a finite extension `P` of `halfErasurePMF` on `Fin 2 × Fin 2 × γ × δ` is
reduced: every symbol of `γ` and `δ` has strictly positive marginal mass, and distinct symbols of
`γ` (respectively `δ`) induce distinct conditional probabilities `Pr(a = 1 | c)` (respectively
`Pr(a = 1 | d)`). -/
def IsReducedExtension {γ δ : Type*} [Fintype γ] [Fintype δ]
    (P : Fin 2 × Fin 2 × γ × δ → ℝ) : Prop :=
  (∀ c : γ, 0 < ∑ abd : Fin 2 × Fin 2 × δ, P (abd.1, abd.2.1, c, abd.2.2)) ∧
  (∀ d : δ, 0 < ∑ abc : Fin 2 × Fin 2 × γ, P (abc.1, abc.2.1, abc.2.2, d)) ∧
  (∀ c₁ c₂ : γ,
    (∑ bd : Fin 2 × δ, P (1, bd.1, c₁, bd.2)) /
        (∑ abd : Fin 2 × Fin 2 × δ, P (abd.1, abd.2.1, c₁, abd.2.2)) =
      (∑ bd : Fin 2 × δ, P (1, bd.1, c₂, bd.2)) /
        (∑ abd : Fin 2 × Fin 2 × δ, P (abd.1, abd.2.1, c₂, abd.2.2)) →
    c₁ = c₂) ∧
  (∀ d₁ d₂ : δ,
    (∑ bc : Fin 2 × γ, P (1, bc.1, bc.2, d₁)) /
        (∑ abc : Fin 2 × Fin 2 × γ, P (abc.1, abc.2.1, abc.2.2, d₁)) =
      (∑ bc : Fin 2 × γ, P (1, bc.1, bc.2, d₂)) /
        (∑ abc : Fin 2 × Fin 2 × γ, P (abc.1, abc.2.1, abc.2.2, d₂)) →
    d₁ = d₂)

/-- First-variable marginal `p_a(a) = ∑_b Q(a, b)` of a joint distribution `Q` on `α × β`. -/
def firstMarginal {α β : Type*} [Fintype β] (Q : α × β → ℝ) (a : α) : ℝ :=
  ∑ b : β, Q (a, b)

/-- Minimum strictly positive atom mass `π_min = inf {p(a) | p(a) > 0}` of a finite distribution. -/
noncomputable def minPosAtom {α : Type*} (p : α → ℝ) : ℝ :=
  sInf {r : ℝ | ∃ a : α, 0 < p a ∧ p a = r}

/-- Predicate that a joint distribution `Q` on `α × β` is mutually deterministic: each `a` occurs
with positive probability alongside at most one `b`, and each `b` alongside at most one `a`
(equivalently, `H(a | b) = H(b | a) = 0`). -/
def IsMutuallyDeterministic {α β : Type*} (Q : α × β → ℝ) : Prop :=
  (∀ a : α, ∀ b₁ b₂ : β, 0 < Q (a, b₁) → 0 < Q (a, b₂) → b₁ = b₂) ∧
  (∀ b : β, ∀ a₁ a₂ : α, 0 < Q (a₁, b) → 0 < Q (a₂, b) → a₁ = a₂)

/-! ## Elementary Shannon entropy, divergence, and Ingleton region calculus -/

section EntropyBasics

open Filter Real Set
open Finset hiding Icc Ico Ioc Ioo Ici Ioi mem_univ

private lemma qt : entropyTerm 0 = 0 := by
  simp [entropyTerm]

private lemma xa : entropyTerm 1 = 0 := by
  simp [entropyTerm]

private lemma xu : entropyTerm (1 / 2) = log 2 / 2 := by
  unfold entropyTerm; rw [one_div, log_inv]; ring

private lemma kc {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) : 0 ≤ entropyTerm x := by
  unfold entropyTerm; rcases eq_or_lt_of_le hx0 with rfl | hpos
  · simp
  · have hlog : log x ≤ 0 := log_nonpos hx0 hx1
    nlinarith

private lemma jc {x : ℝ} (hx0 : 0 < x) (hx1 : x < 1) : 0 < entropyTerm x := by
  unfold entropyTerm; have hlog : log x < 0 := log_neg hx0 hx1; nlinarith

private lemma zy {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    entropyTerm (a * b) = a * entropyTerm b + b * entropyTerm a := by
  rcases eq_or_lt_of_le ha with rfl | hap
  · simp [entropyTerm]
  · rcases eq_or_lt_of_le hb with rfl | hbp
    · simp [entropyTerm]
    · unfold entropyTerm
      rw [log_mul (ne_of_gt hap) (ne_of_gt hbp)]; ring

private lemma xk {x : ℝ} (hx : 0 < x) : HasDerivAt entropyTerm (-log x - 1) x := by
  unfold entropyTerm; have h1 : HasDerivAt (fun t : ℝ => -t) (-1) x := (hasDerivAt_id x).neg
  have h2 : HasDerivAt log x⁻¹ x := hasDerivAt_log (ne_of_gt hx)
  exact (h1.mul h2).congr_deriv (by have : x ≠ 0 := ne_of_gt hx; field_simp; ring)

private lemma zea :
    Tendsto entropyTerm (nhdsWithin 0 (Ioi 0)) (nhds 0) := by
  rw [Metric.tendsto_nhdsWithin_nhds]; intro ε hε
  refine ⟨min 1 ((ε / 2) ^ 2), lt_min one_pos (sq_pos_of_pos (half_pos hε)), ?_⟩
  intro x hx hdist; have hxpos : 0 < x := hx; rw [Real.dist_eq, sub_zero, abs_of_pos hxpos] at hdist
  have hx1 : x < 1 := lt_of_lt_of_le hdist (min_le_left _ _)
  have hxe : x < (ε / 2) ^ 2 := lt_of_lt_of_le hdist (min_le_right _ _)
  have hnonneg : 0 ≤ entropyTerm x := kc hxpos.le hx1.le
  rw [Real.dist_eq, sub_zero, abs_of_nonneg hnonneg]; have hsq : 0 < sqrt x := sqrt_pos.mpr hxpos
  have hlog_inv : log (x⁻¹) = 2 * log ((sqrt x)⁻¹) := by
    have hinv_eq : x⁻¹ = ((sqrt x)⁻¹) ^ 2 := by rw [inv_pow, sq_sqrt hxpos.le]
    rw [hinv_eq, log_pow]; ring
  have hlt : log ((sqrt x)⁻¹) < (sqrt x)⁻¹ :=
    lt_of_le_of_lt (log_le_sub_one_of_pos (inv_pos.mpr hsq)) (by linarith)
  have heta : entropyTerm x = x * log (x⁻¹) := by
    unfold entropyTerm; rw [log_inv]; ring
  have hbound : entropyTerm x < 2 * sqrt x := by
    rw [heta, hlog_inv]
    have hmul : x * (2 * log ((sqrt x)⁻¹)) < x * (2 * (sqrt x)⁻¹) :=
      mul_lt_mul_of_pos_left (by linarith) hxpos
    have hsimp : x * (2 * (sqrt x)⁻¹) = 2 * sqrt x := by
      have hxx : x = sqrt x * sqrt x := (mul_self_sqrt hxpos.le).symm
      calc x * (2 * (sqrt x)⁻¹)
          = 2 * (sqrt x * (sqrt x * (sqrt x)⁻¹)) := by rw [← mul_assoc (sqrt x), ← hxx]; ring
        _ = 2 * sqrt x := by rw [mul_inv_cancel₀ (ne_of_gt hsq), mul_one]
    linarith
  have hsq_lt : sqrt x < ε / 2 := by
    rw [← sqrt_sq (half_pos hε).le]; exact sqrt_lt_sqrt hxpos.le hxe
  linarith

private lemma xn : ContinuousOn entropyTerm (Ici 0) := by
  intro x hx; rcases eq_or_lt_of_le (show 0 ≤ x from hx) with rfl | hpos
  · rw [ContinuousWithinAt, qt]
    have h0 : Tendsto entropyTerm (nhdsWithin 0 {0}) (nhds 0) := tendsto_const_nhds.congr' (by
        filter_upwards [self_mem_nhdsWithin] with y hy
        rw [mem_singleton_iff.mp hy, qt])
    have hunion : Ici (0 : ℝ) = Ioi 0 ∪ {0} := by
      ext y; simp only [Set.mem_Ici, Set.mem_union, Set.mem_Ioi, mem_singleton_iff]
      exact ⟨fun h => (eq_or_lt_of_le h).symm.imp_right Eq.symm,
        fun h => h.elim le_of_lt (fun e => e.ge)⟩
    rw [hunion, nhdsWithin_union]; exact tendsto_sup.mpr ⟨zea, h0⟩
  · exact (xk hpos).continuousAt.continuousWithinAt

private lemma wq {t : ℝ} (ht : 0 < t) : log t ≤ t - 1 := log_le_sub_one_of_pos ht

private lemma qcb {t : ℝ} (ht : 0 < t) (hne : t ≠ 1) : log t < t - 1 := by
  have h := add_one_lt_exp (log_ne_zero_of_pos_of_ne_one ht hne); rw [exp_log ht] at h; linarith

private lemma zdq {a₁ a₂ b₁ b₂ : ℝ} (ha₁ : 0 ≤ a₁) (ha₂ : 0 ≤ a₂)
    (hb₁ : 0 < b₁) (hb₂ : 0 < b₂) :
    (a₁ + a₂) * log ((a₁ + a₂) / (b₁ + b₂)) ≤ a₁ * log (a₁ / b₁) + a₂ * log (a₂ / b₂) := by
  have hb : 0 < b₁ + b₂ := add_pos hb₁ hb₂; rcases eq_or_lt_of_le ha₁ with rfl | ha₁p
  · rcases eq_or_lt_of_le ha₂ with rfl | ha₂p
    · simp
    · simp only [zero_add, zero_mul]
      have hle : a₂ / (b₁ + b₂) ≤ a₂ / b₂ := div_le_div_of_nonneg_left ha₂p.le hb₂ (by linarith)
      exact mul_le_mul_of_nonneg_left (log_le_log (div_pos ha₂p hb) hle) ha₂p.le
  · rcases eq_or_lt_of_le ha₂ with rfl | ha₂p
    · simp only [add_zero, zero_mul]
      have hle : a₁ / (b₁ + b₂) ≤ a₁ / b₁ := div_le_div_of_nonneg_left ha₁p.le hb₁ (by linarith)
      exact mul_le_mul_of_nonneg_left (log_le_log (div_pos ha₁p hb) hle) ha₁p.le
    · have ha : 0 < a₁ + a₂ := add_pos ha₁p ha₂p
      have h1 : log ((b₁ * (a₁ + a₂)) / (a₁ * (b₁ + b₂))) ≤
          (b₁ * (a₁ + a₂)) / (a₁ * (b₁ + b₂)) - 1 :=
        wq (div_pos (mul_pos hb₁ ha) (mul_pos ha₁p hb))
      have h2 : log ((b₂ * (a₁ + a₂)) / (a₂ * (b₁ + b₂))) ≤
          (b₂ * (a₁ + a₂)) / (a₂ * (b₁ + b₂)) - 1 :=
        wq (div_pos (mul_pos hb₂ ha) (mul_pos ha₂p hb))
      have hm1 := mul_le_mul_of_nonneg_left h1 ha₁p.le
      have hm2 := mul_le_mul_of_nonneg_left h2 ha₂p.le
      have hsum : a₁ * ((b₁ * (a₁ + a₂)) / (a₁ * (b₁ + b₂)) - 1) +
          a₂ * ((b₂ * (a₁ + a₂)) / (a₂ * (b₁ + b₂)) - 1) = 0 := by
        field_simp; ring
      have hl1 : log ((b₁ * (a₁ + a₂)) / (a₁ * (b₁ + b₂))) =
          log ((a₁ + a₂) / (b₁ + b₂)) - log (a₁ / b₁) := by
        rw [log_div (ne_of_gt (mul_pos hb₁ ha)) (ne_of_gt (mul_pos ha₁p hb)),
          log_mul (ne_of_gt hb₁) (ne_of_gt ha),
          log_mul (ne_of_gt ha₁p) (ne_of_gt hb),
          log_div (ne_of_gt ha) (ne_of_gt hb),
          log_div (ne_of_gt ha₁p) (ne_of_gt hb₁)]
        ring
      have hl2 : log ((b₂ * (a₁ + a₂)) / (a₂ * (b₁ + b₂))) =
          log ((a₁ + a₂) / (b₁ + b₂)) - log (a₂ / b₂) := by
        rw [log_div (ne_of_gt (mul_pos hb₂ ha)) (ne_of_gt (mul_pos ha₂p hb)),
          log_mul (ne_of_gt hb₂) (ne_of_gt ha),
          log_mul (ne_of_gt ha₂p) (ne_of_gt hb),
          log_div (ne_of_gt ha) (ne_of_gt hb),
          log_div (ne_of_gt ha₂p) (ne_of_gt hb₂)]
        ring
      rw [hl1] at hm1; rw [hl2] at hm2; linarith

private lemma zfr {x y s t : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hxy : x ≠ y)
    (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    s * entropyTerm x + t * entropyTerm y < entropyTerm (s * x + t * y) := by
  have hsum_pos : 0 < s * x + t * y := by
    rcases eq_or_lt_of_le hx with rfl | hxp
    · have hyp : 0 < y := lt_of_le_of_ne hy hxy
      linarith [mul_pos ht hyp]
    · linarith [mul_pos hs hxp, mul_nonneg ht.le hy]
  rcases eq_or_lt_of_le hx with rfl | hxp
  · have hyp : 0 < y := lt_of_le_of_ne hy hxy
    simp only [mul_zero, zero_add, entropyTerm]; rw [log_mul (ne_of_gt ht) (ne_of_gt hyp)]
    have hlogt : log t < 0 := log_neg ht (by linarith); nlinarith [mul_pos ht hyp]
  · rcases eq_or_lt_of_le hy with rfl | hyp
    · simp only [mul_zero, add_zero, entropyTerm]
      rw [log_mul (ne_of_gt hs) (ne_of_gt hxp)]; have hlogs : log s < 0 := log_neg hs (by linarith)
      nlinarith [mul_pos hs hxp]
    · set z := s * x + t * y
      have hne1 : z / x ≠ 1 := by
        intro heq; rw [div_eq_one_iff_eq (ne_of_gt hxp)] at heq
        have : t * (y - x) = 0 := by
          have : s * x + t * y - (s + t) * x = 0 := by rw [hst]; linarith
          linarith
        rcases mul_eq_zero.mp this with ht0 | hyx
        · linarith
        · exact hxy (by linarith)
      have hne2 : z / y ≠ 1 := by
        intro heq; rw [div_eq_one_iff_eq (ne_of_gt hyp)] at heq
        have : s * (x - y) = 0 := by
          have : s * x + t * y - (s + t) * y = 0 := by rw [hst]; linarith
          linarith
        rcases mul_eq_zero.mp this with hs0 | hxy0
        · linarith
        · exact hxy (by linarith)
      have hl1 : log (z / x) < z / x - 1 := qcb (div_pos hsum_pos hxp) hne1
      have hl2 : log (z / y) < z / y - 1 := qcb (div_pos hsum_pos hyp) hne2
      have hm1 := mul_lt_mul_of_pos_left hl1 (mul_pos hs hxp)
      have hm2 := mul_lt_mul_of_pos_left hl2 (mul_pos ht hyp)
      have hrhs : s * x * (z / x - 1) + t * y * (z / y - 1) = 0 := by
        have hxne : x ≠ 0 := ne_of_gt hxp; have hyne : y ≠ 0 := ne_of_gt hyp
        have h1' : s * x * (z / x - 1) = s * z - s * x := by field_simp
        have h2' : t * y * (z / y - 1) = t * z - t * y := by field_simp
        rw [h1', h2']; have : (s + t) * z = z := by rw [hst, one_mul]
        linarith
      rw [log_div (ne_of_gt hsum_pos) (ne_of_gt hxp)] at hm1
      rw [log_div (ne_of_gt hsum_pos) (ne_of_gt hyp)] at hm2; unfold entropyTerm
      have hcomb : s * x * (log z - log x) + t * y * (log z - log y) < 0 := by linarith
      have hexp : s * x * (log z - log x) + t * y * (log z - log y) =
          z * log z - (s * (x * log x) + t * (y * log y)) := by
        simp only [z]; ring
      linarith

private lemma zdn : binaryEntropy 0 = 0 := by
  simp [binaryEntropy, qt, xa]

private lemma zei : binaryEntropy 1 = 0 := by
  simp [binaryEntropy, qt, xa]

private lemma zba : binaryEntropy (1 / 2) = log 2 := by
  unfold binaryEntropy; rw [show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num, xu]; ring

private lemma zdr (x : ℝ) : binaryEntropy (1 - x) = binaryEntropy x := by
  unfold binaryEntropy; rw [sub_sub_cancel, add_comm]

private lemma zeu {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) : 0 ≤ binaryEntropy x :=
  add_nonneg (kc hx0 hx1) (kc (by linarith) (by linarith))

private lemma zel {x : ℝ} (hx0 : 0 < x) (hx1 : x < 1) : 0 < binaryEntropy x :=
  add_pos (jc hx0 hx1) (jc (by linarith) (by linarith))

private lemma zhn {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    binaryEntropy x = 0 ↔ x = 0 ∨ x = 1 := by
  constructor
  · intro h
    rcases eq_or_lt_of_le hx0 with rfl | hp
    · exact Or.inl rfl
    · rcases eq_or_lt_of_le hx1 with rfl | hl
      · exact Or.inr rfl
      · exact absurd h (ne_of_gt (zel hp hl))
  · rintro (rfl | rfl)
    · exact zdn
    · exact zei

private lemma zhi : StrictConcaveOn ℝ (Icc 0 1) binaryEntropy := by
  refine ⟨convex_Icc 0 1, ?_⟩
  intro x hx y hy hxy s t hs ht hst; have h1 := zfr hx.1 hy.1 hxy hs ht hst
  have h1x : 0 ≤ 1 - x := by linarith [hx.2]
  have h1y : 0 ≤ 1 - y := by linarith [hy.2]
  have h1ne : 1 - x ≠ 1 - y := fun h => hxy (by linarith)
  have h2 := zfr h1x h1y h1ne hs ht hst
  have hlin : s * (1 - x) + t * (1 - y) = 1 - (s * x + t * y) := by
    calc s * (1 - x) + t * (1 - y) = (s + t) - (s * x + t * y) := by ring
      _ = 1 - (s * x + t * y) := by rw [hst]
  rw [hlin] at h2
  simp only [binaryEntropy, smul_eq_mul] at *
  linarith

private lemma zho {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hne : x ≠ 1 / 2) :
    binaryEntropy x < log 2 := by
  have hsc := zhi.2 ⟨hx0, hx1⟩ ⟨by linarith, by linarith⟩
    (fun he : x = 1 - x => hne (by linarith))
    (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  simp only [smul_eq_mul, zdr] at hsc
  rw [show (1 / 2 : ℝ) * x + 1 / 2 * (1 - x) = 1 / 2 by ring, zba] at hsc; linarith

private lemma zgo {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) : binaryEntropy x ≤ log 2 := by
  by_cases h : x = 1 / 2
  · rw [h, zba]
  · exact (zho hx0 hx1 h).le

private lemma zcu : ContinuousOn binaryEntropy (Icc 0 1) := by
  have h1 : ContinuousOn entropyTerm (Icc 0 1) := xn.mono (fun x hx => hx.1)
  have h2 : ContinuousOn (fun x : ℝ => entropyTerm (1 - x)) (Icc 0 1) :=
    xn.comp ((continuousOn_const (c := (1 : ℝ))).sub continuousOn_id)
      (fun x hx => sub_nonneg.mpr hx.2)
  exact h1.add h2

private lemma zey {x : ℝ} (hx0 : 0 < x) (hx1 : x < 1) :
    HasDerivAt binaryEntropy (log ((1 - x) / x)) x := by
  unfold binaryEntropy; have h1 := xk hx0
  have h2 : HasDerivAt (fun t : ℝ => entropyTerm (1 - t)) ((-log (1 - x) - 1) * (-1)) x :=
    (xk (sub_pos.mpr hx1)).comp x ((hasDerivAt_id x).const_sub 1)
  exact (h1.add h2).congr_deriv (by rw [log_div (ne_of_gt (sub_pos.mpr hx1)) (ne_of_gt hx0)]; ring)

private lemma zej {α : Type*} [Fintype α] {P : α → ℝ} (hP : IsJointPMF P) (ω : α) :
    P ω ≤ 1 := by
  rw [← hP.2]; exact single_le_sum (fun x _ => hP.1 x) (Finset.mem_univ ω)

private lemma zfa {α : Type*} [Fintype α] {P : α → ℝ} (hP : IsJointPMF P) :
    0 ≤ shannonEntropy P :=
  sum_nonneg fun ω _ => kc (hP.1 ω) (zej hP ω)

private lemma zt {α β : Type*} [Fintype α] [Fintype β] (e : α ≃ β) (P : β → ℝ) :
    shannonEntropy (fun a => P (e a)) = shannonEntropy P :=
  Fintype.sum_equiv e _ _ (fun _ => rfl)

private lemma zeh {α : Type*} [Fintype α] {P Q : α → ℝ}
    (hP : IsJointPMF P) (hQ : IsJointPMF Q) (hsupp : ∀ ω, 0 < P ω → 0 < Q ω) :
    0 ≤ ∑ ω : α, P ω * log (P ω / Q ω) := by
  have hterm : ∀ ω : α, P ω * (1 - Q ω / P ω) ≤ P ω * log (P ω / Q ω) := by
    intro ω; rcases eq_or_lt_of_le (hP.1 ω) with h0 | hpos
    · simp [← h0]
    · have hqp : 0 < Q ω := hsupp ω hpos
      have hl : log (Q ω / P ω) ≤ Q ω / P ω - 1 := wq (div_pos hqp hpos)
      have hlinv : log (Q ω / P ω) = -log (P ω / Q ω) := by
        rw [log_div (ne_of_gt hqp) (ne_of_gt hpos), log_div (ne_of_gt hpos) (ne_of_gt hqp)]; ring
      rw [hlinv] at hl; exact mul_le_mul_of_nonneg_left (by linarith) hpos.le
  refine le_trans ?_ (sum_le_sum fun ω _ => hterm ω)
  have hsimp : ∀ ω : α, P ω * (1 - Q ω / P ω) = P ω - (if P ω = 0 then 0 else Q ω) := by
    intro ω
    by_cases h0 : P ω = 0
    · simp [h0]
    · simp only [h0, ↓reduceIte]
      field_simp
  simp_rw [hsimp, sum_sub_distrib, hP.2]
  have hsub : (∑ ω : α, if P ω = 0 then 0 else Q ω) ≤ ∑ ω : α, Q ω := by
    refine sum_le_sum fun ω _ => ?_
    by_cases h0 : P ω = 0
    · simp [h0, hQ.1 ω]
    · simp [h0]
  linarith [hQ.2]

private lemma zhx {α : Type*} [Fintype α] {P Q : α → ℝ}
    (hP : IsJointPMF P) (hQ : IsJointPMF Q) (hsupp : ∀ ω, 0 < P ω → 0 < Q ω) :
    (∑ ω, P ω * log (P ω / Q ω)) = 0 ↔ ∀ ω, P ω = Q ω := by
  refine ⟨fun heq => ?_, fun h => sum_eq_zero fun ω _ => by
    rw [h ω]; by_cases h0 : Q ω = 0 <;> [simp [h0]; rw [div_self h0, log_one, mul_zero]]⟩
  have hge : ∀ ω, P ω * log (P ω / Q ω) - (P ω - if P ω = 0 then 0 else Q ω) ≥ 0 := fun ω => by
    rcases eq_or_lt_of_le (hP.1 ω) with h0 | hp; · simp [← h0]
    have hq := hsupp ω hp
    have hl := mul_le_mul_of_nonneg_left (wq (div_pos hq hp)) hp.le
    rw [log_div hq.ne' hp.ne', mul_sub, mul_sub, mul_div_cancel₀ _ hp.ne', mul_one] at hl
    rw [if_neg hp.ne', log_div hp.ne' hq.ne', mul_sub]; linarith
  have hle : (∑ ω, if P ω = 0 then 0 else Q ω) ≤ ∑ ω, Q ω :=
    sum_le_sum fun ω _ => by split_ifs <;> [exact hQ.1 ω; exact le_rfl]
  have hs0 : (∑ ω, (P ω * log (P ω / Q ω) - (P ω - if P ω = 0 then 0 else Q ω))) = 0 :=
    le_antisymm (by simp_rw [sum_sub_distrib, heq, hP.2]; linarith [hQ.2])
      (sum_nonneg fun ω _ => hge ω)
  have hqs : (∑ ω, (Q ω - if P ω = 0 then 0 else Q ω)) = 0 := by
    simp_rw [sum_sub_distrib, heq, hP.2] at hs0 ⊢; linarith [hQ.2]
  intro ω; rcases eq_or_lt_of_le (hP.1 ω) with h0 | hp
  · have := (sum_eq_zero_iff_of_nonneg fun x _ =>
      by split_ifs <;> simp [hQ.1 x]).mp hqs ω (Finset.mem_univ ω)
    simp only [← h0, ↓reduceIte, sub_zero] at this; rw [← h0, this]
  · by_contra hne; have hq := hsupp ω hp
    have hpt := (sum_eq_zero_iff_of_nonneg fun x _ => hge x).mp hs0 ω (Finset.mem_univ ω)
    have hlt := mul_lt_mul_of_pos_left (qcb (div_pos hq hp)
      fun h1 => hne ((div_eq_one_iff_eq hp.ne').mp h1).symm) hp
    rw [if_neg hp.ne', log_div hp.ne' hq.ne', mul_sub] at hpt
    rw [log_div hq.ne' hp.ne', mul_sub, mul_sub, mul_div_cancel₀ _ hp.ne', mul_one] at hlt
    linarith

private lemma ku {γ δ : Type*} [Fintype γ] [Fintype δ] {W : γ × δ → ℝ}
    (hW : ∀ cd, 0 ≤ W cd) :
    mutualInfo W = ∑ cd : γ × δ, W cd * log (W cd / ((∑ d, W (cd.1, d)) * ∑ c, W (c, cd.2))) := by
  unfold mutualInfo shannonEntropy entropyTerm
  have ht : ∀ c d, W (c, d) * log (W (c, d) / ((∑ d', W (c, d')) * ∑ c', W (c', d))) =
      W (c, d) * log (W (c, d)) - W (c, d) * log (∑ d', W (c, d')) -
        W (c, d) * log (∑ c', W (c', d)) := fun c d =>
    (eq_or_lt_of_le (hW (c, d))).elim (fun h => by simp [← h]) fun hp => by
      have hu := hp.trans_le (single_le_sum (fun d' _ => hW (c, d')) (Finset.mem_univ d))
      have hv := hp.trans_le (single_le_sum (fun c' _ => hW (c', d)) (Finset.mem_univ c))
      rw [log_div hp.ne' (mul_pos hu hv).ne', log_mul hu.ne' hv.ne']; ring
  simp_rw [Fintype.sum_prod_type, ht, sum_sub_distrib, ← sum_mul, neg_mul, sum_neg_distrib]
  rw [sum_comm (f := fun c d => W (c, d) * log (∑ c', W (c', d)))]; simp_rw [← sum_mul]; ring

private lemma ww {γ δ : Type*} [Fintype γ] [Fintype δ] {W : γ × δ → ℝ}
    (hW : IsJointPMF W) :
    IsJointPMF (fun cd : γ × δ => (∑ d, W (cd.1, d)) * ∑ c, W (c, cd.2)) ∧
      ∀ cd, 0 < W cd → 0 < (∑ d, W (cd.1, d)) * ∑ c, W (c, cd.2) :=
  ⟨⟨fun _ => mul_nonneg (sum_nonneg fun _ _ => hW.1 _) (sum_nonneg fun _ _ => hW.1 _), by
      simp_rw [Fintype.sum_prod_type, ← mul_sum, ← sum_mul]
      rw [← Fintype.sum_prod_type, hW.2, sum_comm, ← Fintype.sum_prod_type, hW.2, one_mul]⟩,
    fun cd h => mul_pos (h.trans_le (single_le_sum (fun d _ => hW.1 (cd.1, d)) (Finset.mem_univ _)))
      (h.trans_le (single_le_sum (fun c _ => hW.1 (c, cd.2)) (Finset.mem_univ _)))⟩

private lemma vl {γ δ : Type*} [Fintype γ] [Fintype δ] {W : γ × δ → ℝ}
    (hW : IsJointPMF W) : 0 ≤ mutualInfo W := by
  rw [ku hW.1]; exact zeh hW (ww hW).1 (ww hW).2

private lemma xw {γ δ : Type*} [Fintype γ] [Fintype δ] {W : γ × δ → ℝ}
    (hW : IsJointPMF W) :
    mutualInfo W = 0 ↔ ∀ c d, W (c, d) = (∑ d', W (c, d')) * ∑ c', W (c', d) := by
  rw [ku hW.1, zhx hW (ww hW).1 (ww hW).2]
  exact Prod.forall

private lemma kg {ι : Type*} [Fintype ι] {f : ι → ℝ} {w : ℝ}
    (hw : 0 < w) (hf : ∀ i, 0 ≤ f i) (hfs : (∑ i, f i) = w) :
    w * shannonEntropy (fun i => f i / w) = (∑ i, entropyTerm (f i)) - entropyTerm w := by
  unfold shannonEntropy; rw [mul_sum]
  simp_rw [show ∀ i, w * entropyTerm (f i / w) = entropyTerm (f i) + f i * log w from fun i =>
    (eq_or_lt_of_le (hf i)).elim (fun h => by simp [← h, qt]) fun hp => by
      unfold entropyTerm; rw [log_div hp.ne' hw.ne']; have := hw.ne'; field_simp; ring,
    sum_add_distrib, ← sum_mul, hfs]; unfold entropyTerm; ring

private lemma zdt {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    {T : α × β × γ → ℝ} (hT : ∀ abc, 0 ≤ T abc) :
    condMutualInfo T = ∑ c, (∑ ab : α × β, T (ab.1, ab.2, c)) *
      mutualInfo (fun ab : α × β => T (ab.1, ab.2, c) / ∑ q : α × β, T (q.1, q.2, c)) := by
  have hf : ∀ c, (∑ ab : α × β, T (ab.1, ab.2, c)) *
      mutualInfo (fun ab : α × β => T (ab.1, ab.2, c) / ∑ q : α × β, T (q.1, q.2, c)) =
      (∑ a, entropyTerm (∑ b, T (a, b, c))) + (∑ b, entropyTerm (∑ a, T (a, b, c))) -
        (∑ ab : α × β, entropyTerm (T (ab.1, ab.2, c))) -
        entropyTerm (∑ ab : α × β, T (ab.1, ab.2, c)) := fun c => by
    rcases eq_or_lt_of_le (sum_nonneg fun (ab : α × β) _ => hT (ab.1, ab.2, c)) with h0 | hp
    · have hz : ∀ a b, T (a, b, c) = 0 := fun a b =>
        (sum_eq_zero_iff_of_nonneg fun q : α × β => fun _ => hT (q.1, q.2, c)).mp h0.symm
          (a, b) (Finset.mem_univ _)
      simp [hz, qt]
    · unfold mutualInfo
      simp_rw [div_eq_mul_inv (b := ∑ q : α × β, T (q.1, q.2, c)), ← sum_mul, ← div_eq_mul_inv]
      rw [mul_sub, mul_add, kg hp
          (fun a => sum_nonneg fun b _ => hT (a, b, c))
          (Fintype.sum_prod_type fun q : α × β => T (q.1, q.2, c)).symm,
        kg hp (fun b => sum_nonneg fun a _ => hT (a, b, c))
          (sum_comm.trans (Fintype.sum_prod_type fun q : α × β => T (q.1, q.2, c)).symm),
        kg hp (fun q : α × β => hT (q.1, q.2, c)) rfl]; ring
  simp_rw [hf, sum_sub_distrib, sum_add_distrib]; unfold condMutualInfo shannonEntropy
  simp_rw [Fintype.sum_prod_type]
  rw [sum_comm (f := fun a c => entropyTerm (∑ b, T (a, b, c))),
    sum_comm (f := fun b c => entropyTerm (∑ a, T (a, b, c))),
    show (∑ a, ∑ b, ∑ c, entropyTerm (T (a, b, c))) = ∑ c, ∑ a, ∑ b, entropyTerm (T (a, b, c)) from
      (sum_congr rfl fun _ _ => sum_comm).trans sum_comm]

private lemma wf {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    {T : α × β × γ → ℝ} (hT : IsJointPMF T) : 0 ≤ condMutualInfo T := by
  rw [zdt hT.1]
  refine sum_nonneg fun c _ => ?_
  set wc : ℝ := ∑ ab : α × β, T (ab.1, ab.2, c)
  rcases eq_or_lt_of_le (sum_nonneg fun (ab : α × β) _ => hT.1 (ab.1, ab.2, c)) with h0 | hpos
  · rw [show wc = 0 from h0.symm, zero_mul]
  · refine mul_nonneg hpos.le (vl
      ⟨fun ab : α × β => div_nonneg (hT.1 (ab.1, ab.2, c)) hpos.le, ?_⟩)
    rw [show (∑ ω : α × β, T (ω.1, ω.2, c) / wc) = wc / wc by
      simp_rw [div_eq_mul_inv, ← sum_mul]; rfl, div_self (ne_of_gt hpos)]

private lemma wn {ι : Type*} [Fintype ι] {f : ι → ℝ}
    (hf : ∀ i, 0 ≤ f i) (huniq : ∀ i₁ i₂, 0 < f i₁ → 0 < f i₂ → i₁ = i₂) :
    (∑ i : ι, entropyTerm (f i)) = entropyTerm (∑ i : ι, f i) := by
  by_cases hex : ∃ i, 0 < f i
  · rcases hex with ⟨i₀, hi₀⟩
    have hz : ∀ i, i ≠ i₀ → f i = 0 := fun i hi =>
      le_antisymm (le_of_not_gt fun hp => hi (huniq i i₀ hp hi₀)) (hf i)
    rw [sum_eq_single i₀ (fun i _ hi => by rw [hz i hi, qt])
        (fun h => (h (Finset.mem_univ i₀)).elim),
      sum_eq_single i₀ (fun i _ hi => hz i hi) (fun h => (h (Finset.mem_univ i₀)).elim)]
  · have hz : ∀ i, f i = 0 := fun i => le_antisymm (le_of_not_gt fun hp => hex ⟨i, hp⟩) (hf i)
    simp only [hz, qt, sum_const_zero]

private lemma kz {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    {T : α × β × γ → ℝ} (hT : ∀ abc, 0 ≤ T abc)
    (hdet : IsMutuallyDeterministic (fun ab : α × β => ∑ c : γ, T (ab.1, ab.2, c))) :
    condMutualInfo T = shannonEntropy (fun ac : α × γ => ∑ b : β, T (ac.1, b, ac.2)) -
        shannonEntropy (fun c : γ => ∑ ab : α × β, T (ab.1, ab.2, c)) := by
  have hpos_sum : ∀ a b c, 0 < T (a, b, c) → 0 < ∑ c', T (a, b, c') := fun a b c hp =>
    lt_of_lt_of_le hp (single_le_sum (fun c' _ => hT (a, b, c')) (Finset.mem_univ c))
  have hent_a : shannonEntropy T =
      shannonEntropy (fun ac : α × γ => ∑ b : β, T (ac.1, b, ac.2)) := by
    unfold shannonEntropy; rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    refine sum_congr rfl fun a _ => ?_
    rw [Fintype.sum_prod_type, sum_comm]
    exact sum_congr rfl fun c _ => wn (fun b => hT (a, b, c))
      (fun b₁ b₂ h1 h2 => hdet.1 a b₁ b₂ (hpos_sum a b₁ c h1) (hpos_sum a b₂ c h2))
  have hent_b : shannonEntropy T =
      shannonEntropy (fun bc : β × γ => ∑ a : α, T (a, bc.1, bc.2)) := by
    unfold shannonEntropy; rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    have hsw : (∑ a : α, ∑ x : β × γ, entropyTerm (T (a, x))) =
        ∑ b : β, ∑ c : γ, ∑ a : α, entropyTerm (T (a, b, c)) := by
      calc ∑ a : α, ∑ x : β × γ, entropyTerm (T (a, x))
          = ∑ a : α, ∑ b : β, ∑ c : γ, entropyTerm (T (a, b, c)) :=
            sum_congr rfl fun a _ => Fintype.sum_prod_type _
        _ = ∑ b : β, ∑ a : α, ∑ c : γ, entropyTerm (T (a, b, c)) := sum_comm
        _ = ∑ b : β, ∑ c : γ, ∑ a : α, entropyTerm (T (a, b, c)) :=
            sum_congr rfl fun b _ => sum_comm
    rw [hsw]
    exact sum_congr rfl fun b _ => sum_congr rfl fun c _ =>
      wn (fun a => hT (a, b, c))
        (fun a₁ a₂ h1 h2 => hdet.2 b a₁ a₂ (hpos_sum a₁ b c h1) (hpos_sum a₂ b c h2))
  unfold condMutualInfo; rw [← hent_b, hent_a]; ring

private lemma vp {α β : Type*} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    (hQ : ∀ ab, 0 ≤ Q ab) (hdet : IsMutuallyDeterministic Q) :
    mutualInfo Q = shannonEntropy (firstMarginal Q) := by
  have heq1 : shannonEntropy Q = shannonEntropy (firstMarginal Q) := by
    unfold shannonEntropy firstMarginal; rw [Fintype.sum_prod_type]
    exact sum_congr rfl fun a _ => wn (fun b => hQ (a, b)) (hdet.1 a)
  have heq2 : shannonEntropy Q = shannonEntropy (fun b : β => ∑ a : α, Q (a, b)) := by
    unfold shannonEntropy; rw [Fintype.sum_prod_type, sum_comm]
    exact sum_congr rfl fun b _ => wn (fun a => hQ (a, b)) (hdet.2 b)
  unfold mutualInfo
  change shannonEntropy (firstMarginal Q) + shannonEntropy (fun b : β => ∑ a : α, Q (a, b)) -
    shannonEntropy Q = shannonEntropy (firstMarginal Q)
  linarith

private lemma zgr {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    {T : α × β × γ → ℝ} (hT : IsJointPMF T)
    (hdet : IsMutuallyDeterministic (fun ab : α × β => ∑ c : γ, T (ab.1, ab.2, c))) :
    condMutualInfo T ≤ mutualInfo (fun ab : α × β => ∑ c : γ, T (ab.1, ab.2, c)) := by
  rw [kz hT.1 hdet,
    vp (fun ab => sum_nonneg fun c _ => hT.1 (ab.1, ab.2, c)) hdet]
  have hmi : 0 ≤ mutualInfo (fun ac : α × γ => ∑ b : β, T (ac.1, b, ac.2)) := by
    refine vl ⟨fun ac => sum_nonneg fun b _ => hT.1 (ac.1, b, ac.2), ?_⟩
    rw [Fintype.sum_prod_type]
    calc ∑ a : α, ∑ c : γ, ∑ b : β, T (a, b, c)
        = ∑ a : α, ∑ b : β, ∑ c : γ, T (a, b, c) := sum_congr rfl fun _ _ => sum_comm
      _ = ∑ ω : α × β × γ, T ω := by
          rw [Fintype.sum_prod_type]
          exact sum_congr rfl fun a _ =>
            (Fintype.sum_prod_type (fun bc : β × γ => T (a, bc.1, bc.2))).symm
      _ = 1 := hT.2
  unfold mutualInfo at hmi; unfold firstMarginal
  have he1 : (fun a : α => ∑ c : γ, ∑ b : β, T (a, b, c)) =
      fun a : α => ∑ b : β, ∑ c : γ, T (a, b, c) := funext fun _ => sum_comm
  have he2 : (fun c : γ => ∑ a : α, ∑ b : β, T (a, b, c)) =
      fun c : γ => ∑ ab : α × β, T (ab.1, ab.2, c) :=
    funext fun c => (Fintype.sum_prod_type (fun ab : α × β => T (ab.1, ab.2, c))).symm
  rw [he1, he2] at hmi; linarith

private lemma zhz {s : ℝ} (hs : 0 ≤ s) :
    ∃ (m : ℕ) (R : Fin (m + 1) → ℝ), IsJointPMF R ∧ shannonEntropy R = s := by
  obtain ⟨m, hm⟩ : ∃ m : ℕ, s ≤ log ((m + 1 : ℕ) : ℝ) := by
    obtain ⟨k, hk⟩ := exists_nat_gt (exp s)
    refine ⟨k, ?_⟩
    have hpos : (0 : ℝ) < (k + 1 : ℕ) := by positivity
    rw [← exp_le_exp, exp_log hpos]; push_cast; linarith
  set N : ℝ := ((m + 1 : ℕ) : ℝ); have hNpos : 0 < N := by positivity
  set R : ℝ → Fin (m + 1) → ℝ := fun t i => (1 - t) * (if i = 0 then 1 else 0) + t * N⁻¹
  have hpmf : ∀ t ∈ Icc (0 : ℝ) 1, IsJointPMF (R t) := by
    intro t ht
    refine ⟨fun i => ?_, ?_⟩
    · simp only [R]
      by_cases hi : i = 0
      · simp only [hi, ↓reduceIte, mul_one]
        exact add_nonneg (sub_nonneg.mpr ht.2) (mul_nonneg ht.1 (inv_nonneg.mpr hNpos.le))
      · simp only [hi, ↓reduceIte, mul_zero, zero_add]
        exact mul_nonneg ht.1 (inv_nonneg.mpr hNpos.le)
    · simp only [R, sum_add_distrib, ← mul_sum, sum_ite_eq',
        Finset.mem_univ, ↓reduceIte, mul_one, sum_const, card_univ,
        Fintype.card_fin, nsmul_eq_mul]
      have hNN : ((m + 1 : ℕ) : ℝ) * N⁻¹ = 1 := mul_inv_cancel₀ (ne_of_gt hNpos); rw [hNN]; ring
  have hcont : ContinuousOn (fun t : ℝ => shannonEntropy (R t)) (Icc 0 1) := by
    unfold shannonEntropy
    refine continuousOn_finsetSum Finset.univ fun i _ => ?_
    refine xn.comp ?_ (fun t ht => (hpmf t ht).1 i)
    exact (((continuousOn_const (c := (1 : ℝ))).sub continuousOn_id).mul continuousOn_const).add
      (continuousOn_id.mul continuousOn_const)
  have h0 : shannonEntropy (R 0) = 0 := by
    unfold shannonEntropy
    refine sum_eq_zero fun i _ => ?_
    by_cases hi : i = 0 <;> simp [R, hi, qt, xa]
  have h1 : shannonEntropy (R 1) = log N := by
    unfold shannonEntropy; have hpt : ∀ i : Fin (m + 1), R 1 i = N⁻¹ := fun i => by simp [R]
    simp_rw [hpt, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; unfold entropyTerm
    rw [log_inv]; simp only [N]; field_simp
  have hmem : s ∈ Icc (shannonEntropy (R 0)) (shannonEntropy (R 1)) := by
    rw [h0, h1]; exact ⟨hs, hm⟩
  obtain ⟨t, ht, hts⟩ := intermediate_value_Icc zero_le_one hcont hmem
  exact ⟨m, R t, hpmf t ht, hts⟩

private lemma zk {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ] (T : α × β × γ → ℝ) :
    (∑ a, ∑ b, ∑ c, T (a, b, c)) = ∑ ω, T ω := by
  symm
  rw [Fintype.sum_prod_type]
  exact sum_congr rfl fun a _ => Fintype.sum_prod_type (fun bc : β × γ => T (a, bc.1, bc.2))

private lemma zo {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
    (P : α × β × γ × δ → ℝ) :
    (∑ a, ∑ b, ∑ c, ∑ d, P (a, b, c, d)) = ∑ ω, P ω := by
  symm
  rw [Fintype.sum_prod_type]
  exact sum_congr rfl fun a _ =>
    (zk (fun bcd : β × γ × δ => P (a, bcd.1, bcd.2.1, bcd.2.2))).symm

private lemma kx {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
    {P : α × β × γ × δ → ℝ} (hP : IsJointPMF P) :
    IsJointPMF (fun abc : α × β × γ => ∑ d : δ, P (abc.1, abc.2.1, abc.2.2, d)) ∧
    IsJointPMF (fun abd : α × β × δ => ∑ c : γ, P (abd.1, abd.2.1, c, abd.2.2)) ∧
    IsJointPMF (fun cd : γ × δ => ∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2)) := by
  refine ⟨⟨fun _ => sum_nonneg fun _ _ => hP.1 _,
      (zk (fun abc : α × β × γ => ∑ d : δ, P (abc.1, abc.2.1, abc.2.2, d))).symm.trans
        ((zo P).trans hP.2)⟩,
    ⟨fun _ => sum_nonneg fun _ _ => hP.1 _, ?_⟩,
    ⟨fun _ => sum_nonneg fun _ _ => hP.1 _, ?_⟩⟩
  · refine (zk
      (fun abd : α × β × δ => ∑ c : γ, P (abd.1, abd.2.1, c, abd.2.2))).symm.trans ?_
    refine (sum_congr rfl fun a _ =>
      sum_congr rfl fun b _ => sum_comm).trans ((zo P).trans hP.2)
  · refine sum_comm.trans ?_
    refine (Fintype.sum_prod_type
      (fun ab : α × β => ∑ cd : γ × δ, P (ab.1, ab.2, cd.1, cd.2))).trans ?_
    refine (sum_congr rfl fun a _ => sum_congr rfl fun b _ =>
      Fintype.sum_prod_type (fun cd : γ × δ => P (a, b, cd.1, cd.2))).trans ?_
    exact (zo P).trans hP.2

private lemma xs {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    {t : ℝ × ℝ × ℝ} (ht : t ∈ ingletonRegion Q) :
    0 ≤ t.1 ∧ 0 ≤ t.2.1 ∧ 0 ≤ t.2.2 := by
  obtain ⟨γ, δ, hγ, hδ, P, hP, -, heq⟩ := ht; rcases kx (hP := hP) with ⟨h1, h2, h3⟩
  have hx : t.1 = condMutualInfo (fun abc : α × β × γ => ∑ d : δ, P (abc.1, abc.2.1, abc.2.2, d)) :=
    (congrArg Prod.fst heq).symm
  have hy : t.2.1 = condMutualInfo (fun abd : α × β × δ => ∑ c : γ, P (abd.1, abd.2.1, c,
    abd.2.2)) :=
    (congrArg (fun q => q.2.1) heq).symm
  have hz : t.2.2 = mutualInfo (fun cd : γ × δ => ∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2)) :=
    (congrArg (fun q => q.2.2) heq).symm
  rw [hx, hy, hz]; exact ⟨wf h1, wf h2, vl h3⟩

private lemma wv {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    {x y z : ℝ} (h : (x, y, z) ∈ ingletonRegion Q) :
    (y, x, z) ∈ ingletonRegion Q := by
  rcases h with ⟨γ, δ, _, _, P, hP, hM, heq⟩
  refine ⟨δ, γ, inferInstance, inferInstance, fun ω => P (ω.1, ω.2.1, ω.2.2.2, ω.2.2.1), ?_, ?_, ?_⟩
  · refine ⟨fun _ => hP.1 _, ?_⟩
    rw [← zo]
    calc ∑ a, ∑ b, ∑ d, ∑ c, P (a, b, c, d)
        = ∑ a, ∑ b, ∑ c, ∑ d, P (a, b, c, d) :=
          sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_comm
      _ = 1 := by rw [zo, hP.2]
  · intro ab; rw [← hM ab, Fintype.sum_prod_type, Fintype.sum_prod_type, sum_comm]
  · rcases Prod.mk.inj heq with ⟨hx, hyz⟩
    rcases Prod.mk.inj hyz with ⟨hy, hz⟩
    refine Prod.ext hy (Prod.ext hx ?_)
    rw [← hz]; unfold ingletonTriple mutualInfo shannonEntropy; dsimp only
    have hsw : (∑ cd : δ × γ, entropyTerm (∑ ab : α × β, P (ab.1, ab.2, cd.2, cd.1))) =
        ∑ cd : γ × δ, entropyTerm (∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2)) := by
      rw [Fintype.sum_prod_type, Fintype.sum_prod_type, sum_comm]
    rw [hsw]; ring

private lemma xq {α β : Type*} [Fintype α] [Fintype β] {P : α → ℝ} {R : β → ℝ}
    (hP : IsJointPMF P) (hR : IsJointPMF R) :
    shannonEntropy (fun ω : α × β => P ω.1 * R ω.2) = shannonEntropy P + shannonEntropy R := by
  unfold shannonEntropy; rw [Fintype.sum_prod_type]
  have hpt : ∀ a : α, (∑ b : β, entropyTerm (P a * R b)) =
      P a * shannonEntropy R + entropyTerm (P a) := fun a => by
    simp_rw [fun b => zy (hP.1 a) (hR.1 b), sum_add_distrib, ← mul_sum,
      ← sum_mul, hR.2, one_mul]; rfl
  simp_rw [hpt, sum_add_distrib, ← sum_mul, hP.2, one_mul]; unfold shannonEntropy; ring

private lemma wg {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    {x y z z' : ℝ} (h : (x, y, z) ∈ ingletonRegion Q) (hzz : z ≤ z') :
    (x, y, z') ∈ ingletonRegion Q := by
  rcases h with ⟨γ, δ, _, _, P, hP, hM, heq⟩
  obtain ⟨m, R, hR, hRent⟩ := zhz (sub_nonneg.mpr hzz)
  let P' : α × β × (γ × Fin (m + 1)) × (δ × Fin (m + 1)) → ℝ := fun ω =>
    if ω.2.2.1.2 = ω.2.2.2.2 then P (ω.1, ω.2.1, ω.2.2.1.1, ω.2.2.2.1) * R ω.2.2.1.2 else 0
  have hsk : ∀ a b c k, (∑ dk, P' (a, b, (c, k), dk)) = (∑ d, P (a, b, c, d)) * R k :=
    fun _ _ _ _ => by simp only [P', Fintype.sum_prod_type, sum_ite_eq, Finset.mem_univ,
      ↓reduceIte, sum_mul]
  have hsk2 : ∀ a b d k, (∑ ck, P' (a, b, ck, (d, k))) = (∑ c, P (a, b, c, d)) * R k :=
    fun _ _ _ _ => by simp only [P', Fintype.sum_prod_type, sum_ite_eq', Finset.mem_univ,
      ↓reduceIte, sum_mul]
  have hcmi : ∀ {Γ : Type} [Fintype Γ] (T : α × β × Γ → ℝ), IsJointPMF T →
      condMutualInfo (fun ω : α × β × (Γ × Fin (m + 1)) => T (ω.1, ω.2.1, ω.2.2.1) * R ω.2.2.2) =
        condMutualInfo T := fun {Γ} _ T hT => by
    have hp : ∀ {ι : Type} [Fintype ι] (g : ι × Γ → ℝ), IsJointPMF g →
        shannonEntropy (fun x : ι × (Γ × Fin (m + 1)) => g (x.1, x.2.1) * R x.2.2) =
          shannonEntropy g + shannonEntropy R := fun {ι} _ g hg =>
      (zt (Equiv.prodAssoc ι Γ (Fin (m + 1))).symm
        (fun p : (ι × Γ) × Fin (m + 1) => g p.1 * R p.2)).trans (xq hg hR)
    unfold condMutualInfo; simp_rw [← sum_mul]
    rw [hp (fun ac => ∑ b, T (ac.1, b, ac.2)) ⟨fun _ => sum_nonneg fun _ _ => hT.1 _, by
          rw [Fintype.sum_prod_type, show (∑ a, ∑ c, ∑ b, T (a, b, c)) =
            ∑ a, ∑ b, ∑ c, T (a, b, c) from sum_congr rfl fun _ _ => sum_comm, zk, hT.2]⟩,
        hp (fun bc => ∑ a, T (a, bc.1, bc.2)) ⟨fun _ => sum_nonneg fun _ _ => hT.1 _, by
          rw [Fintype.sum_prod_type, show (∑ b, ∑ c, ∑ a, T (a, b, c)) =
            ∑ b, ∑ a, ∑ c, T (a, b, c) from sum_congr rfl fun _ _ => sum_comm,
            sum_comm, zk, hT.2]⟩,
        show shannonEntropy (fun q : α × β × (Γ × Fin (m + 1)) =>
            T (q.1, q.2.1, q.2.2.1) * R q.2.2.2) = shannonEntropy T + shannonEntropy R from
          (zt (⟨fun q => ((q.1, q.2.1, q.2.2.1), q.2.2.2),
              fun p => (p.1.1, p.1.2.1, (p.1.2.2, p.2)), fun _ => rfl, fun _ => rfl⟩ :
              (α × β × (Γ × Fin (m + 1))) ≃ ((α × β × Γ) × Fin (m + 1)))
            (fun p : (α × β × Γ) × Fin (m + 1) => T p.1 * R p.2)).trans
          (xq hT hR),
        show shannonEntropy (fun c : Γ × Fin (m + 1) =>
            (∑ i : α × β, T (i.1, i.2, c.1)) * R c.2) =
            shannonEntropy (fun c : Γ => ∑ ab : α × β, T (ab.1, ab.2, c)) + shannonEntropy R from
          xq (P := fun c : Γ => ∑ ab : α × β, T (ab.1, ab.2, c)) (R := R)
            ⟨fun _ => sum_nonneg fun _ _ => hT.1 _, by
            rw [sum_comm, Fintype.sum_prod_type, zk, hT.2]⟩ hR]; ring
  rcases kx hP with ⟨hTc, hTd, hW⟩
  refine ⟨_, _, inferInstance, inferInstance, P',
    ⟨fun _ => by dsimp [P']; split_ifs <;> [exact mul_nonneg (hP.1 _) (hR.1 _); exact le_rfl], by
      rw [← zo]; simp_rw [show ∀ a b, (∑ c : γ × Fin (m + 1), ∑ d, P' (a, b, c, d)) =
          ∑ c, ∑ k, ∑ d, P' (a, b, (c, k), d) from fun a b =>
            Fintype.sum_prod_type (fun ck : γ × Fin (m + 1) => ∑ d, P' (a, b, ck, d)), hsk,
        ← mul_sum, hR.2, mul_one]; rw [zo, hP.2]⟩,
    fun ab => by
      have h := hM ab; rw [Fintype.sum_prod_type] at h
      rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
      simp_rw [hsk, ← mul_sum, hR.2, mul_one]; exact h, ?_⟩
  rcases Prod.mk.inj heq with ⟨rfl, hyz⟩; rcases Prod.mk.inj hyz with ⟨rfl, rfl⟩
  unfold ingletonTriple
  refine Prod.ext (by
      rw [show (fun q : α × β × (γ × Fin (m + 1)) => ∑ dk, P' (q.1, q.2.1, q.2.2, dk)) =
        fun q => (∑ d, P (q.1, q.2.1, q.2.2.1, d)) * R q.2.2.2 from
        funext fun q => hsk q.1 q.2.1 q.2.2.1 q.2.2.2]
      exact hcmi (fun q => ∑ d, P (q.1, q.2.1, q.2.2, d)) hTc)
    (Prod.ext (by
      rw [show (fun q : α × β × (δ × Fin (m + 1)) => ∑ ck, P' (q.1, q.2.1, ck, q.2.2)) =
        fun q => (∑ c, P (q.1, q.2.1, c, q.2.2.1)) * R q.2.2.2 from
        funext fun q => hsk2 q.1 q.2.1 q.2.2.1 q.2.2.2]
      exact hcmi (fun q => ∑ c, P (q.1, q.2.1, c, q.2.2)) hTd) ?_)
  let W (cd : γ × δ) := ∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2)
  dsimp only
  have hW' : (fun p : (γ × Fin (m + 1)) × (δ × Fin (m + 1)) =>
      ∑ ab : α × β, P' (ab.1, ab.2, p.1, p.2)) =
      fun p => if p.1.2 = p.2.2 then W (p.1.1, p.2.1) * R p.1.2 else 0 :=
    funext fun ⟨ck, dk⟩ => by
      dsimp only [P']; split_ifs <;> [exact (sum_mul _ _ _).symm; exact sum_const_zero]
  rw [hW']; unfold mutualInfo
  have hm1 : (fun ck : γ × Fin (m + 1) => ∑ dk : δ × Fin (m + 1),
      if ck.2 = dk.2 then W (ck.1, dk.1) * R ck.2 else 0) = fun ck => (∑ d, W (ck.1, d)) * R ck.2 :=
    funext fun ⟨c, k⟩ => by simp only [Fintype.sum_prod_type, sum_ite_eq, Finset.mem_univ,
      ↓reduceIte, sum_mul]
  have hm2 : (fun dk : δ × Fin (m + 1) => ∑ ck : γ × Fin (m + 1),
      if ck.2 = dk.2 then W (ck.1, dk.1) * R ck.2 else 0) = fun dk => (∑ c, W (c, dk.1)) * R dk.2 :=
    funext fun ⟨d, k⟩ => by simp only [Fintype.sum_prod_type, sum_ite_eq', Finset.mem_univ,
      ↓reduceIte, sum_mul]
  have hj : shannonEntropy (fun p : (γ × Fin (m + 1)) × (δ × Fin (m + 1)) =>
      if p.1.2 = p.2.2 then W (p.1.1, p.2.1) * R p.1.2 else 0) = shannonEntropy W +
        shannonEntropy R := by
    rw [← xq hW hR]; unfold shannonEntropy; simp only [Fintype.sum_prod_type]
    refine sum_congr rfl fun c _ => sum_comm.trans
      (sum_congr rfl fun d _ => sum_congr rfl fun k _ => ?_)
    rw [sum_eq_single k (fun k' _ h => by simp [h.symm, qt])
      (fun h => (h (Finset.mem_univ k)).elim), if_pos rfl]
    simp only [W, Fintype.sum_prod_type]
  have he1 : shannonEntropy (fun ck : γ × Fin (m + 1) => (∑ d, W (ck.1, d)) * R ck.2) =
      shannonEntropy (fun c => ∑ d, W (c, d)) + shannonEntropy R :=
    xq (P := fun c => ∑ d, W (c, d)) (R := R)
      ⟨fun _ => sum_nonneg fun _ _ => hW.1 _, (Fintype.sum_prod_type W).symm.trans hW.2⟩ hR
  have he2 : shannonEntropy (fun dk : δ × Fin (m + 1) => (∑ c, W (c, dk.1)) * R dk.2) =
      shannonEntropy (fun d => ∑ c, W (c, d)) + shannonEntropy R :=
    xq (P := fun d => ∑ c, W (c, d)) (R := R)
      ⟨fun _ => sum_nonneg fun _ _ => hW.1 _,
        sum_comm.trans ((Fintype.sum_prod_type W).symm.trans hW.2)⟩ hR
  rw [hm1, hm2, hj, he1, he2]; unfold mutualInfo at hRent; linarith [hRent]

private lemma wy {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    (hQ : IsJointPMF Q) :
    (mutualInfo Q, mutualInfo Q, 0) ∈ ingletonRegion Q := by
  refine ⟨Unit, Unit, inferInstance, inferInstance, fun ω => Q (ω.1, ω.2.1), ?_, ?_, ?_⟩
  · refine ⟨fun ω => hQ.1 _, ?_⟩
    simp only [Fintype.sum_prod_type, Fintype.sum_unique]; have := hQ.2
    simp only [Fintype.sum_prod_type] at this; exact this
  · intro ab
    simp
  · have hcmi : condMutualInfo (fun abc : α × β × Unit => Q (abc.1, abc.2.1)) = mutualInfo Q := by
      unfold condMutualInfo mutualInfo shannonEntropy
      simp only [Fintype.sum_prod_type, Fintype.sum_unique]
      have h1 : (∑ ω : α × β, Q ω) = 1 := hQ.2; simp only [Fintype.sum_prod_type] at h1
      rw [h1, xa, sub_zero]
    have hmi : mutualInfo (fun _ : Unit × Unit => ∑ ab : α × β, Q ab) = 0 := by
      unfold mutualInfo shannonEntropy; simp [hQ.2, xa]
    unfold ingletonTriple; simp only [Fintype.sum_unique, hcmi, hmi]

private lemma zfc {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    (hQ : IsJointPMF Q) {x y z s : ℝ} (h : (x, y, z) ∈ ingletonRegion Q) (hs : s ∈ Icc 0 1) :
    (x, s * y + (1 - s) * mutualInfo Q, s * z) ∈ ingletonRegion Q := by
  rcases h with ⟨γ, δ, _, _, P, hP, hM, heq⟩; rcases kx hP with ⟨_, hT, hW⟩
  let P' : α × β × γ × (δ ⊕ Unit) → ℝ := fun ω => Sum.elim (fun d => s * P (ω.1, ω.2.1, ω.2.2.1, d))
      (fun _ => (1 - s) * ∑ d, P (ω.1, ω.2.1, ω.2.2.1, d)) ω.2.2.2
  have hsd : ∀ a b c, (∑ du, P' (a, b, c, du)) = ∑ d, P (a, b, c, d) := fun _ _ _ => by
    simp [P', Fintype.sum_sum_type, ← mul_sum]; ring
  have hse : ∀ {ι : Type} [Fintype ι] (f : ι × δ → ℝ) (g : ι → ℝ), IsJointPMF f → IsJointPMF g →
      shannonEntropy (fun p : ι × (δ ⊕ Unit) =>
        Sum.elim (fun d => s * f (p.1, d)) (fun _ => (1 - s) * g p.1) p.2) =
      s * shannonEntropy f + (1 - s) * shannonEntropy g + binaryEntropy s := fun f g hf hg => by
    unfold shannonEntropy binaryEntropy
    simp only [Fintype.sum_prod_type, Fintype.sum_sum_type, Fintype.sum_unique, Sum.elim_inl,
      Sum.elim_inr, sum_add_distrib, fun i d => zy hs.1 (hf.1 (i, d)),
      fun i => zy (sub_nonneg.mpr hs.2) (hg.1 i), ← mul_sum, ← sum_mul,
      show (∑ i, ∑ d, f (i, d)) = 1 by rw [← Fintype.sum_prod_type, hf.2], hg.2, one_mul]; ring
  have hse1 : ∀ (f : δ → ℝ), IsJointPMF f →
      shannonEntropy (Sum.elim (fun d => s * f d) (fun _ : Unit => 1 - s)) =
      s * shannonEntropy f + binaryEntropy s := fun f hf => by
    have h := hse (fun p : Unit × δ => f p.2) (fun _ => 1)
      ⟨fun p => hf.1 p.2, by simpa [Fintype.sum_prod_type] using hf.2⟩
      ⟨fun _ => zero_le_one, by simp⟩
    simpa [shannonEntropy, Fintype.sum_prod_type, xa] using h
  refine ⟨γ, δ ⊕ Unit, inferInstance, inferInstance, P', ⟨fun ⟨_, _, _, du⟩ => by
      cases du
      · exact mul_nonneg hs.1 (hP.1 _)
      · exact mul_nonneg (sub_nonneg.mpr hs.2) (sum_nonneg fun _ _ => hP.1 _),
      by rw [← zo]; simp_rw [hsd]; rw [zo, hP.2]⟩,
    fun ab => by
      have h := hM ab; rw [Fintype.sum_prod_type] at h
      rw [Fintype.sum_prod_type]; simp_rw [hsd]; exact h,
    ?_⟩
  rcases Prod.mk.inj heq with ⟨rfl, hyz⟩; rcases Prod.mk.inj hyz with ⟨rfl, rfl⟩
  unfold ingletonTriple
  refine Prod.ext (by
      rw [show (fun q : α × β × γ => ∑ du, P' (q.1, q.2.1, q.2.2, du)) =
        fun q => ∑ d, P (q.1, q.2.1, q.2.2, d) from funext fun q => hsd q.1 q.2.1 q.2.2])
    (Prod.ext ?_ ?_)
  · let T (abd : α × β × δ) := ∑ c, P (abd.1, abd.2.1, c, abd.2.2)
    have hsc : ∀ a b du, (∑ c, P' (a, b, c, du)) =
        Sum.elim (fun d => s * T (a, b, d)) (fun _ => (1 - s) * Q (a, b)) du := fun a b du => by
      cases du
      · simp [P', T, ← mul_sum]
      · simp only [P', Sum.elim_inr, ← mul_sum]
        rw [← Fintype.sum_prod_type (fun cd : γ × δ => P (a, b, cd.1, cd.2)), hM (a, b)]
    unfold condMutualInfo mutualInfo; simp_rw [hsc]
    have hm1 := hse (fun ad : α × δ => ∑ b, T (ad.1, b, ad.2)) (fun a => ∑ b, Q (a, b))
      ⟨fun _ => sum_nonneg fun _ _ => hT.1 _, by
        rw [Fintype.sum_prod_type]; simp_rw [sum_comm (f := fun d b => T (_, b, d))]
        rw [zk, hT.2]⟩
      ⟨fun _ => sum_nonneg fun _ _ => hQ.1 _, by rw [← Fintype.sum_prod_type, hQ.2]⟩
    have hm2 := hse (fun bd : β × δ => ∑ a, T (a, bd.1, bd.2)) (fun b => ∑ a, Q (a, b))
      ⟨fun _ => sum_nonneg fun _ _ => hT.1 _, by
        rw [Fintype.sum_prod_type]; simp_rw [sum_comm (f := fun d a => T (a, _, d))]
        rw [sum_comm, zk, hT.2]⟩
      ⟨fun _ => sum_nonneg fun _ _ => hQ.1 _, by rw [sum_comm, ← Fintype.sum_prod_type, hQ.2]⟩
    have hm3 : shannonEntropy (fun ω : α × β × (δ ⊕ Unit) =>
        Sum.elim (fun d => s * T (ω.1, ω.2.1, d)) (fun _ => (1 - s) * Q (ω.1, ω.2.1)) ω.2.2) =
        s * shannonEntropy T + (1 - s) * shannonEntropy Q + binaryEntropy s :=
      ((zt (Equiv.prodAssoc α β (δ ⊕ Unit)).symm
        (fun p : (α × β) × (δ ⊕ Unit) => Sum.elim (fun d => s * T (p.1.1, p.1.2, d))
          (fun _ => (1 - s) * Q p.1) p.2)).trans
        (hse (fun p : (α × β) × δ => T (p.1.1, p.1.2, p.2)) Q
          ⟨fun _ => hT.1 _, by rw [Fintype.sum_prod_type, Fintype.sum_prod_type, zk, hT.2]⟩
          hQ)).trans (congrArg (fun u => s * u + (1 - s) * shannonEntropy Q +
            binaryEntropy s) (zt (Equiv.prodAssoc α β δ) T))
    have hm4 := hse1 (fun d => ∑ ab : α × β, T (ab.1, ab.2, d))
      ⟨fun _ => sum_nonneg fun _ _ => hT.1 _, by rw [sum_comm, Fintype.sum_prod_type, zk,
        hT.2]⟩
    have s1 : ∀ p : α × (δ ⊕ Unit), (∑ b, Sum.elim (fun d => s * T (p.1, b, d)) (fun _ => (1 - s) *
      Q (p.1, b)) p.2) =
      Sum.elim (fun d => s * ∑ b, T (p.1, b, d)) (fun _ => (1 - s) * ∑ b, Q (p.1, b)) p.2 := fun ⟨_,
        du⟩ => by cases du <;> simp [mul_sum]
    have s2 : ∀ p : β × (δ ⊕ Unit), (∑ a, Sum.elim (fun d => s * T (a, p.1, d)) (fun _ => (1 - s) *
      Q (a, p.1)) p.2) =
      Sum.elim (fun d => s * ∑ a, T (a, p.1, d)) (fun _ => (1 - s) * ∑ a, Q (a, p.1)) p.2 := fun ⟨_,
        du⟩ => by cases du <;> simp [mul_sum]
    have s4 : (fun du : δ ⊕ Unit => ∑ ab : α × β, Sum.elim (fun d => s * T (ab.1, ab.2,
      d)) (fun _ => (1 - s) * Q ab) du) =
      Sum.elim (fun d => s * ∑ ab : α × β, T (ab.1, ab.2, d)) (fun _ => 1 - s) := by
      ext du; cases du <;> simp [← mul_sum, hQ.2]
    simp_rw [s1, s2, s4]; rw [hm1, hm2, hm3, hm4]; ring
  · let W (cd : γ × δ) := ∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2)
    let u (c : γ) := ∑ d, W (c, d)
    have hu : IsJointPMF u := ⟨fun _ => sum_nonneg fun _ _ => hW.1 _,
      by rw [← Fintype.sum_prod_type, hW.2]⟩
    have hW' : (fun p : γ × (δ ⊕ Unit) => ∑ ab : α × β, P' (ab.1, ab.2, p.1, p.2)) =
        fun p => Sum.elim (fun d => s * W (p.1, d)) (fun _ => (1 - s) * u p.1) p.2 := by
      ext ⟨c, du⟩; cases du
      · simp [P', W, ← mul_sum]
      · simp only [P', W, u, Sum.elim_inr, ← mul_sum]; rw [sum_comm]
    dsimp only; unfold mutualInfo; rw [hW', hse W u hW hu]
    have mc : (fun c => ∑ du : δ ⊕ Unit, Sum.elim (fun d => s * W (c, d)) (fun _ => (1 - s) *
      u c) du) = u := by
      ext c; simp [Fintype.sum_sum_type, ← mul_sum, u]; ring
    have md : (fun du : δ ⊕ Unit => ∑ c, Sum.elim (fun d => s * W (c, d)) (fun _ => (1 - s) *
      u c) du) =
        Sum.elim (fun d => s * ∑ c, W (c, d)) (fun _ => 1 - s) := by
      ext du; cases du <;> simp [← mul_sum, hu.2]
    rw [mc, md, hse1 (fun d => ∑ c, W (c, d))
      ⟨fun _ => sum_nonneg fun _ _ => hW.1 _, by rw [sum_comm,
      ← Fintype.sum_prod_type, hW.2]⟩]
    change _ = s * (shannonEntropy u + _ - _); ring

private lemma wk {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    (hQ : IsJointPMF Q) {x y z x' y' z' : ℝ} (h : (x, y, z) ∈ ingletonRegion Q)
    (hxx : x ≤ x') (hx' : x' ≤ mutualInfo Q)
    (hyy : y ≤ y') (hy' : y' ≤ mutualInfo Q) (hzz : z ≤ z') :
    (x', y', z') ∈ ingletonRegion Q := by
  set r := mutualInfo Q
  have hstep_y : ∃ z₁ ≤ z, (x, y', z₁) ∈ ingletonRegion Q := by
    rcases eq_or_lt_of_le (le_trans hyy hy') with hyr | hylt
    · refine ⟨z, le_rfl, ?_⟩
      have : y' = y := by linarith
      rwa [this]
    · set s := (r - y') / (r - y)
      have hs0 : 0 ≤ s := div_nonneg (by linarith) (by linarith)
      have hs1 : s ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
      have hz0 : 0 ≤ z := (xs h).2.2
      have hseg := zfc hQ h ⟨hs0, hs1⟩
      have hy_eq : s * y + (1 - s) * r = y' := by
        have hne : r - y ≠ 0 := by linarith
        simp only [s]; field_simp; ring
      rw [hy_eq] at hseg; exact ⟨s * z, mul_le_of_le_one_left hz0 hs1, hseg⟩
  rcases hstep_y with ⟨z₁, hz₁, h₁⟩; have h₁s := wv h₁
  have hstep_x : ∃ z₂ ≤ z₁, (y', x', z₂) ∈ ingletonRegion Q := by
    rcases eq_or_lt_of_le (le_trans hxx hx') with hxr | hxlt
    · refine ⟨z₁, le_rfl, ?_⟩
      have : x' = x := by linarith
      rwa [this]
    · set s := (r - x') / (r - x)
      have hs0 : 0 ≤ s := div_nonneg (by linarith) (by linarith)
      have hs1 : s ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
      have hz₁0 : 0 ≤ z₁ := (xs h₁).2.2
      have hseg := zfc hQ h₁s ⟨hs0, hs1⟩
      have hx_eq : s * x + (1 - s) * r = x' := by
        have hne : r - x ≠ 0 := by linarith
        simp only [s]; field_simp; ring
      rw [hx_eq] at hseg; exact ⟨s * z₁, mul_le_of_le_one_left hz₁0 hs1, hseg⟩
  rcases hstep_x with ⟨z₂, hz₂, h₂⟩
  exact wg (wv h₂) (by linarith)

private lemma zdo {α β : Type} [Fintype α] [Fintype β] (Q : α × β → ℝ)
    (x y : ℝ) : BddBelow {z : ℝ | (x, y, z) ∈ ingletonRegion Q} :=
  ⟨0, fun _ hz => (xs hz).2.2⟩

private lemma zem {α₁ β₁ α₂ β₂ γ δ : Type} [Fintype α₁] [Fintype β₁]
    [Fintype α₂] [Fintype β₂] [Fintype γ] [Fintype δ] (fa : α₁ ≃ α₂) (fb : β₁ ≃ β₂)
    (P : α₂ × β₂ × γ × δ → ℝ) :
    ingletonTriple (fun ω : α₁ × β₁ × γ × δ => P (fa ω.1, fb ω.2.1, ω.2.2.1, ω.2.2.2)) =
      ingletonTriple P := by
  have hc : ∀ {Γ : Type} [Fintype Γ] (T : α₂ × β₂ × Γ → ℝ),
      condMutualInfo (fun q : α₁ × β₁ × Γ => T (fa q.1, fb q.2.1, q.2.2)) = condMutualInfo T :=
    fun {Γ} _ T => by
      unfold condMutualInfo shannonEntropy
      have h1 := Fintype.sum_equiv (fa.prodCongr (Equiv.refl Γ))
        (fun ac : α₁ × Γ => entropyTerm (∑ b, T (fa ac.1, fb b, ac.2)))
        (fun ac : α₂ × Γ => entropyTerm (∑ b, T (ac.1, b, ac.2))) fun ac => congrArg entropyTerm
        (Fintype.sum_equiv fb _ (fun b => T (fa ac.1, b, ac.2)) fun _ => rfl)
      have h2 := Fintype.sum_equiv (fb.prodCongr (Equiv.refl Γ))
        (fun bc : β₁ × Γ => entropyTerm (∑ a, T (fa a, fb bc.1, bc.2)))
        (fun bc : β₂ × Γ => entropyTerm (∑ a, T (a, bc.1, bc.2))) fun bc => congrArg entropyTerm
        (Fintype.sum_equiv fa _ (fun a => T (a, fb bc.1, bc.2)) fun _ => rfl)
      have h3 := Fintype.sum_equiv (fa.prodCongr (fb.prodCongr (Equiv.refl Γ)))
        (fun q : α₁ × β₁ × Γ => entropyTerm (T (fa q.1, fb q.2.1, q.2.2)))
        (fun q : α₂ × β₂ × Γ => entropyTerm (T q)) fun _ => rfl
      have h4 : ∀ c, (∑ ab : α₁ × β₁, T (fa ab.1, fb ab.2, c)) = ∑ ab : α₂ × β₂, T (ab.1, ab.2, c)
        :=
        fun c => Fintype.sum_equiv (fa.prodCongr fb) _ (fun ab => T (ab.1, ab.2, c)) fun _ => rfl
      rw [h1, h2, h3]; simp_rw [h4]
  unfold ingletonTriple
  refine Prod.ext (hc fun q => ∑ d, P (q.1, q.2.1, q.2.2, d))
    (Prod.ext (hc fun q => ∑ c, P (q.1, q.2.1, c, q.2.2)) ?_)
  rw [show (fun cd : γ × δ => ∑ ab : α₁ × β₁, P (fa ab.1, fb ab.2, cd.1, cd.2)) =
    fun cd : γ × δ => ∑ ab : α₂ × β₂, P (ab.1, ab.2, cd.1, cd.2) from funext fun cd =>
    Fintype.sum_equiv (fa.prodCongr fb) (fun ab : α₁ × β₁ => P (fa ab.1, fb ab.2, cd.1, cd.2))
      (fun ab : α₂ × β₂ => P (ab.1, ab.2, cd.1, cd.2)) fun _ => rfl]

private lemma wx {α₁ β₁ α₂ β₂ : Type} [Fintype α₁] [Fintype β₁]
    [Fintype α₂] [Fintype β₂] (ea : α₁ ≃ α₂) (eb : β₁ ≃ β₂) (Q : α₂ × β₂ → ℝ) :
    ingletonRegion (fun ab : α₁ × β₁ => Q (ea ab.1, eb ab.2)) = ingletonRegion Q := by
  have hs : ∀ {A₁ B₁ A₂ B₂ : Type} [Fintype A₁] [Fintype B₁] [Fintype A₂] [Fintype B₂]
      (fa : A₁ ≃ A₂) (fb : B₁ ≃ B₂) (R : A₂ × B₂ → ℝ),
      ingletonRegion R ⊆ ingletonRegion (fun ab => R (fa ab.1, fb ab.2)) := by
    rintro A₁ B₁ A₂ B₂ _ _ _ _ fa fb R _ ⟨γ, δ, _, _, P, hP, hM, rfl⟩
    exact ⟨γ, δ, inferInstance, inferInstance, fun ω => P (fa ω.1, fb ω.2.1, ω.2.2.1, ω.2.2.2),
      ⟨fun _ => hP.1 _, (Fintype.sum_equiv (fa.prodCongr (fb.prodCongr (Equiv.refl _))) _ P
        fun _ => rfl).trans hP.2⟩, fun ab => hM (fa ab.1, fb ab.2), zem fa fb
          P⟩
  exact Subset.antisymm (by simpa using hs ea.symm eb.symm fun ab => Q (ea ab.1, eb ab.2))
    (hs ea eb Q)

private lemma vo {α β : Type} [Fintype α] [Fintype β]
    (Q : α × β → ℝ) : ingletonRegion Q ⊆ stabilizedIngletonRegion Q := by
  intro t ht
  refine subset_closure (Set.mem_iUnion.mpr ⟨1, Set.mem_iUnion.mpr ⟨le_rfl, t, ?_, ?_⟩⟩)
  · let hea : (Fin 1 → α) ≃ α := Equiv.funUnique (Fin 1) α
    let heb : (Fin 1 → β) ≃ β := Equiv.funUnique (Fin 1) β
    have hq : iidPairPMF Q 1 = fun ab : (Fin 1 → α) × (Fin 1 → β) => Q (hea ab.1, heb ab.2) := by
      ext ab; simp [iidPairPMF, hea, heb]
    rw [hq, wx hea heb Q]; exact ht
  · simp

private lemma zfk {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    {n : ℕ} (hn : 1 ≤ n) {t : ℝ × ℝ × ℝ} (ht : t ∈ ingletonRegion (iidPairPMF Q n)) :
    scaleTriple (n : ℝ)⁻¹ t ∈ stabilizedIngletonRegion Q :=
  subset_closure (Set.mem_iUnion.mpr ⟨n, Set.mem_iUnion.mpr ⟨hn, t, ht, rfl⟩⟩)

private lemma zbz {κ : Type*} [Fintype κ] (f : κ → ℝ) (n : ℕ) :
    (∑ g : Fin n → κ, ∏ i : Fin n, f (g i)) = (∑ k : κ, f k) ^ n := by
  have h := (Fintype.prod_sum (fun (_ : Fin n) (k : κ) => f k)).symm
  simpa only [prod_const, card_univ, Fintype.card_fin] using h

private lemma zfu {κ : Type*} [Fintype κ] {p : κ → ℝ} (hp : IsJointPMF p) (n : ℕ) :
    IsJointPMF (fun g : Fin n → κ => ∏ i : Fin n, p (g i)) := by
  refine ⟨fun g => prod_nonneg fun i _ => hp.1 (g i), ?_⟩
  rw [zbz, hp.2, one_pow]

private lemma zhg {κ : Type*} [Fintype κ] {p : κ → ℝ} (hp : IsJointPMF p) :
    ∀ n : ℕ, shannonEntropy (fun g : Fin n → κ => ∏ i : Fin n, p (g i)) = (n : ℝ) * shannonEntropy p
  | 0 => by
    unfold shannonEntropy
    simp [xa]
  | n + 1 => by
    let e : (κ × (Fin n → κ)) ≃ (Fin (n + 1) → κ) :=
      ⟨fun q => Fin.cons q.1 q.2, fun g => (g 0, Fin.tail g),
        fun _ => by simp, fun g => Fin.cons_self_tail g⟩
    have hpull : shannonEntropy (fun g : Fin (n + 1) → κ => ∏ i : Fin (n + 1), p (g i)) =
        shannonEntropy (fun q : κ × (Fin n → κ) => p q.1 * ∏ i : Fin n, p (q.2 i)) := by
      rw [← zt e]
      refine congrArg shannonEntropy (funext fun q => ?_)
      simp [e, Fin.prod_univ_succ]
    rw [hpull, xq hp (zfu hp n), zhg hp n]; push_cast; ring

private lemma wd {α β : Type*} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    (hQ : IsJointPMF Q) (n : ℕ) : IsJointPMF (iidPairPMF Q n) := by
  refine ⟨fun ab => prod_nonneg fun i _ => hQ.1 (ab.1 i, ab.2 i), ?_⟩
  unfold iidPairPMF
  let e : ((Fin n → α) × (Fin n → β)) ≃ (Fin n → α × β) :=
    ⟨fun ab i => (ab.1 i, ab.2 i), fun f => (fun i => (f i).1, fun i => (f i).2),
      fun _ => rfl, fun _ => rfl⟩
  have heq : (∑ ab : (Fin n → α) × (Fin n → β), ∏ i : Fin n, Q (ab.1 i, ab.2 i)) =
      ∑ f : Fin n → α × β, ∏ i : Fin n, Q (f i) :=
    Fintype.sum_equiv e _ _ (fun _ => rfl)
  rw [heq, zbz, hQ.2, one_pow]

private lemma zht {α β : Type*} [Fintype β] (Q : α × β → ℝ)
    (n : ℕ) (a : Fin n → α) :
    firstMarginal (iidPairPMF Q n) a = ∏ i : Fin n, firstMarginal Q (a i) := by
  unfold firstMarginal iidPairPMF
  exact (Fintype.prod_sum (fun (i : Fin n) (b : β) => Q (a i, b))).symm

private lemma zes {α β : Type*} {Q : α × β → ℝ}
    (hQ : ∀ ab, 0 ≤ Q ab) (hdet : IsMutuallyDeterministic Q) (n : ℕ) :
    IsMutuallyDeterministic (iidPairPMF Q n) := by
  have hpos_all : ∀ a : Fin n → α, ∀ b : Fin n → β,
      0 < iidPairPMF Q n (a, b) → ∀ i : Fin n, 0 < Q (a i, b i) := by
    intro a b hp i
    refine lt_of_le_of_ne (hQ (a i, b i)) fun h0 => ?_
    have hz : iidPairPMF Q n (a, b) = 0 := prod_eq_zero (Finset.mem_univ i) h0.symm; linarith
  refine ⟨fun a b₁ b₂ h1 h2 => funext fun i => hdet.1 (a i) (b₁ i) (b₂ i)
      (hpos_all a b₁ h1 i) (hpos_all a b₂ h2 i),
    fun b a₁ a₂ h1 h2 => funext fun i => hdet.2 (b i) (a₁ i) (a₂ i)
      (hpos_all a₁ b h1 i) (hpos_all a₂ b h2 i)⟩

end EntropyBasics

/-! ## Coordinate bijection and differential geometry of the half-erasure surface -/

section AnalyticGeometry

open Filter Real Set
open Finset hiding Icc Ico Ioc Ioo Ici Ioi mem_univ

private lemma ka : halfCoordMap (1 / 2) = 0 := by
  unfold halfCoordMap; rw [sub_self, qt, zero_add, sub_self]

private lemma xx : halfCoordMap 1 = log 2 := by
  unfold halfCoordMap; rw [show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num, xa, sub_zero, xu]
  ring

private lemma wu : ContinuousOn halfCoordMap (Icc (1 / 2) 1) := by
  unfold halfCoordMap
  have h1 : ContinuousOn (fun t : ℝ => entropyTerm (t - 1 / 2)) (Icc (1 / 2) 1) :=
    xn.comp (continuousOn_id.sub continuousOn_const) (fun _ ht => sub_nonneg.mpr ht.1)
  have h2 : ContinuousOn entropyTerm (Icc (1 / 2) 1) :=
    xn.mono (fun u hu => show (0 : ℝ) ≤ u by linarith [hu.1])
  exact (h1.add continuousOn_const).sub h2

private lemma zgq {t : ℝ} (ht : 1 / 2 < t) :
    HasDerivAt halfCoordMap (log (2 * t / (2 * t - 1))) t := by
  unfold halfCoordMap; have ht1 : 0 < t - 1 / 2 := by linarith
  have ht0 : 0 < t := by linarith
  have hd1 : HasDerivAt (fun u : ℝ => entropyTerm (u - 1 / 2)) (-log (t - 1 / 2) - 1) t := by
    have h := (xk ht1).comp t ((hasDerivAt_id t).sub_const (1 / 2 : ℝ))
    exact h.congr_deriv (mul_one _)
  have hd2 : HasDerivAt entropyTerm (-log t - 1) t := xk ht0
  refine ((hd1.add (hasDerivAt_const t (entropyTerm (1 / 2)))).sub hd2).congr_deriv ?_
  have hratio : 2 * t / (2 * t - 1) = t / (t - 1 / 2) := by
    have : 2 * t - 1 ≠ 0 := by linarith
    have : t - 1 / 2 ≠ 0 := by linarith
    field_simp
  rw [hratio, log_div (ne_of_gt ht0) (ne_of_gt ht1)]; ring

private lemma xe {t : ℝ} (ht : 1 / 2 < t) : 0 < log (2 * t / (2 * t - 1)) := by
  apply log_pos
  rw [one_lt_div (by linarith)]; linarith

private lemma zcs {t : ℝ} (ht : 1 / 2 < t) :
    HasDerivAt (fun u : ℝ => log (2 * u / (2 * u - 1))) (-(1 / (t * (2 * t - 1)))) t := by
  have h1 : 0 < 2 * t := by linarith
  have h2 : 0 < 2 * t - 1 := by linarith
  have hfn : (fun u : ℝ => log (2 * u / (2 * u - 1))) =ᶠ[nhds t]
      (fun u : ℝ => log (2 * u) - log (2 * u - 1)) := by
    filter_upwards [Ioi_mem_nhds ht] with u (hu : 1 / 2 < u)
    exact log_div (by linarith) (by linarith)
  have hd1 := (hasDerivAt_log (ne_of_gt h1)).comp t ((hasDerivAt_id t).const_mul (2 : ℝ))
  have hd2 := (hasDerivAt_log (ne_of_gt h2)).comp t
    (((hasDerivAt_id t).const_mul (2 : ℝ)).sub_const (1 : ℝ))
  refine ((hd1.sub hd2).congr_of_eventuallyEq hfn).congr_deriv ?_
  have : t ≠ 0 := by linarith
  have : 2 * t - 1 ≠ 0 := by linarith
  field_simp; ring

private lemma xh {a b : ℝ} {f f' : ℝ → ℝ}
    (hcont : ContinuousOn f (Icc a b))
    (hderiv : ∀ x ∈ Ioo a b, HasDerivAt f (f' x) x)
    (hpos : ∀ x ∈ Ioo a b, 0 < f' x) :
    StrictMonoOn f (Icc a b) := by
  intro x hx y hy hxy
  obtain ⟨c, hc, hceq⟩ := exists_hasDerivAt_eq_slope f f' hxy
    (hcont.mono (Icc_subset_Icc hx.1 hy.2))
    (fun z hz => hderiv z ⟨lt_of_le_of_lt hx.1 hz.1, lt_of_lt_of_le hz.2 hy.2⟩)
  have hcpos : 0 < f' c := hpos c ⟨lt_of_le_of_lt hx.1 hc.1, lt_of_lt_of_le hc.2 hy.2⟩
  rw [hceq, lt_div_iff₀ (sub_pos.mpr hxy), zero_mul] at hcpos; linarith

private lemma str7 {a b : ℝ} {f f' : ℝ → ℝ}
    (hcont : ContinuousOn f (Icc a b))
    (hderiv : ∀ x ∈ Ioo a b, HasDerivAt f (f' x) x)
    (hneg : ∀ x ∈ Ioo a b, f' x < 0) :
    StrictAntiOn f (Icc a b) := by
  have h := xh hcont.neg
    (fun x hx => (hderiv x hx).neg) (fun x hx => neg_pos.mpr (hneg x hx))
  intro x hx y hy hxy; exact neg_lt_neg_iff.mp (h hx hy hxy)

private lemma str0 {a b : ℝ} {f f' : ℝ → ℝ}
    (hcont : ContinuousOn f (Icc a b))
    (hderiv : ∀ x ∈ Ioo a b, HasDerivAt f (f' x) x)
    (hmono : StrictMonoOn f' (Ioo a b)) :
    StrictConvexOn ℝ (Icc a b) f := by
  refine ⟨convex_Icc a b, ?_⟩
  intro x hx y hy hxy s t hs ht hst
  wlog hlt : x < y generalizing x y s t
  · have hyx : y < x := lt_of_le_of_ne (le_of_not_gt hlt) (Ne.symm hxy)
    have h := this hy hx (Ne.symm hxy) ht hs (by linarith) hyx; simpa only [add_comm] using h
  set z := s * x + t * y
  have hxz : x < z := by
    have : z - x = t * (y - x) := by simp only [z, show s = 1 - t by linarith]; ring
    linarith [mul_pos ht (sub_pos.mpr hlt)]
  have hzy : z < y := by
    have : y - z = s * (y - x) := by simp only [z, show t = 1 - s by linarith]; ring
    linarith [mul_pos hs (sub_pos.mpr hlt)]
  obtain ⟨c₁, hc₁, heq₁⟩ := exists_hasDerivAt_eq_slope f f' hxz
    (hcont.mono (Icc_subset_Icc hx.1 (le_trans hzy.le hy.2)))
    (fun u hu => hderiv u ⟨lt_of_le_of_lt hx.1 hu.1, lt_of_lt_of_le (lt_trans hu.2 hzy) hy.2⟩)
  obtain ⟨c₂, hc₂, heq₂⟩ := exists_hasDerivAt_eq_slope f f' hzy
    (hcont.mono (Icc_subset_Icc (le_trans hx.1 hxz.le) hy.2))
    (fun u hu => hderiv u ⟨lt_of_le_of_lt hx.1 (lt_trans hxz hu.1), lt_of_lt_of_le hu.2 hy.2⟩)
  have hcmp : f' c₁ < f' c₂ := hmono
    ⟨lt_of_le_of_lt hx.1 hc₁.1, lt_of_lt_of_le (lt_trans hc₁.2 hzy) hy.2⟩
    ⟨lt_of_le_of_lt hx.1 (lt_trans hxz hc₂.1), lt_of_lt_of_le hc₂.2 hy.2⟩
    (lt_trans hc₁.2 hc₂.1)
  rw [heq₁, heq₂, div_lt_div_iff₀ (sub_pos.mpr hxz) (sub_pos.mpr hzy)] at hcmp
  have hdz1 : z - x = t * (y - x) := by
    have hs' : s = 1 - t := by linarith
    simp only [z, hs']; ring
  have hdz2 : y - z = s * (y - x) := by
    have ht' : t = 1 - s := by linarith
    simp only [z, ht']; ring
  rw [hdz1, hdz2] at hcmp
  have hfactor : (f z - (s * f x + t * f y)) * (y - x) < 0 := by
    have hid : (f z - f x) * (s * (y - x)) - (f y - f z) * (t * (y - x)) =
        ((s + t) * f z - (s * f x + t * f y)) * (y - x) := by ring
    rw [hst, one_mul] at hid; linarith
  simp only [smul_eq_mul]; exact lt_of_sub_neg (neg_of_mul_neg_left hfactor (sub_pos.mpr hlt).le)

private lemma xi : StrictMonoOn halfCoordMap (Icc (1 / 2) 1) :=
  xh wu (fun _ ht => zgq ht.1)
    (fun _ ht => xe ht.1)

private lemma zhw : StrictConcaveOn ℝ (Icc (1 / 2) 1) halfCoordMap := by
  have hsc : StrictConvexOn ℝ (Icc (1 / 2) 1) (fun t => -halfCoordMap t) := by
    refine str0 wu.neg
      (fun t ht => (zgq ht.1).neg) ?_
    intro t₁ ht₁ t₂ ht₂ hlt
    apply neg_lt_neg
    have hanti : StrictAntiOn (fun u : ℝ => log (2 * u / (2 * u - 1))) (Icc t₁ t₂) :=
      str7 (fun u hu => (zcs
          (lt_of_lt_of_le ht₁.1 hu.1)).continuousAt.continuousWithinAt)
        (fun u hu => zcs (lt_trans ht₁.1 hu.1))
        (fun u hu => by
          have hu' : 1 / 2 < u := lt_trans ht₁.1 hu.1
          exact neg_lt_zero.mpr (div_pos one_pos (mul_pos (by linarith) (by linarith))))
    exact hanti ⟨le_rfl, hlt.le⟩ ⟨hlt.le, le_rfl⟩ hlt
  refine ⟨convex_Icc _ _, fun x hx y hy hxy s t hs ht hst => ?_⟩
  have h := hsc.2 hx hy hxy hs ht hst
  simp only [smul_eq_mul] at h ⊢; change -halfCoordMap _ < _ at h; linarith

private lemma xt : MapsTo halfCoordMap (Icc (1 / 2) 1) (Icc 0 (log 2)) := by
  intro t ht; rw [← ka, ← xx]
  exact ⟨xi.monotoneOn ⟨le_rfl, by norm_num⟩ ht ht.1,
    xi.monotoneOn ht ⟨by norm_num, le_rfl⟩ ht.2⟩

private lemma zhm : SurjOn halfCoordMap (Icc (1 / 2) 1) (Icc 0 (log 2)) := by
  intro x hx; rw [← ka, ← xx] at hx
  exact intermediate_value_Icc (by norm_num) wu hx

private lemma zgd {x : ℝ} (hx : x ∈ Icc 0 (log 2)) :
    halfCoordInv x ∈ Icc (1 / 2) 1 ∧ halfCoordMap (halfCoordInv x) = x := by
  obtain ⟨t, ht, htx⟩ := zhm hx
  have heq : halfCoordInv x = t := by
    unfold halfCoordInv
    refine le_antisymm (csInf_le ⟨1 / 2, fun u hu => hu.1.1⟩ ⟨ht, htx.ge⟩) ?_
    refine le_csInf ⟨t, ht, htx.ge⟩ fun u hu => ?_
    by_contra hlt
    have hfu : halfCoordMap u < halfCoordMap t :=
      xi hu.1 ht (lt_of_not_ge hlt)
    linarith [hu.2]
  rw [heq]; exact ⟨ht, htx⟩

private lemma qs {x : ℝ} (hx : x ∈ Icc 0 (log 2)) : halfCoordInv x ∈ Icc (1 / 2) 1 :=
  (zgd hx).1

private lemma zm {x : ℝ} (hx : x ∈ Icc 0 (log 2)) :
    halfCoordMap (halfCoordInv x) = x :=
  (zgd hx).2

private lemma xb {t : ℝ} (ht : t ∈ Icc (1 / 2) 1) :
    halfCoordInv (halfCoordMap t) = t :=
  xi.injOn (qs (xt ht)) ht
    (zm (xt ht))

private lemma vn : halfCoordInv 0 = 1 / 2 := by
  rw [← ka]; exact xb ⟨le_rfl, by norm_num⟩

private lemma vi : halfCoordInv (log 2) = 1 := by
  rw [← xx]; exact xb ⟨by norm_num, le_rfl⟩

private lemma xp : StrictMonoOn halfCoordInv (Icc 0 (log 2)) := by
  intro x hx y hy hxy
  by_contra hge
  have hle := xi.monotoneOn (qs hy) (qs hx)
    (le_of_not_gt hge)
  rw [zm hy, zm hx] at hle; linarith

private lemma qx {x : ℝ} (hx : x ∈ Ioo 0 (log 2)) :
    halfCoordInv x ∈ Ioo (1 / 2) 1 := by
  have hlog2 : 0 < log 2 := log_pos (by norm_num); rw [← vn, ← vi]
  exact ⟨xp ⟨le_rfl, hlog2.le⟩ ⟨hx.1.le, hx.2.le⟩ hx.1,
    xp ⟨hx.1.le, hx.2.le⟩ ⟨hlog2.le, le_rfl⟩ hx.2⟩

private lemma vs : ContinuousOn halfCoordInv (Icc 0 (log 2)) := by
  intro x hx; rw [Metric.continuousWithinAt_iff]; intro ε hε; set t := halfCoordInv x
  have ht : t ∈ Icc (1 / 2) 1 := qs hx
  have hlow : ∃ δ₁ > 0, ∀ y ∈ Icc 0 (log 2), x - δ₁ < y → t - ε < halfCoordInv y := by
    rcases eq_or_lt_of_le ht.1 with heq | hgt
    · refine ⟨1, one_pos, fun y hy _ => ?_⟩
      linarith [(qs hy).1]
    · set t₁ := max (1 / 2) (t - ε / 2)
      have ht₁_mem : t₁ ∈ Icc (1 / 2) 1 := ⟨le_max_left _ _,
        max_le (by norm_num) (by linarith [ht.2])⟩
      have ht₁_lt : t₁ < t := max_lt hgt (by linarith)
      have hft₁ : halfCoordMap t₁ < x := by
        rw [← zm hx]; exact xi ht₁_mem ht ht₁_lt
      refine ⟨x - halfCoordMap t₁, sub_pos.mpr hft₁, fun y hy hdy => ?_⟩
      have hfy : halfCoordMap t₁ < y := by linarith
      have hlt : t₁ < halfCoordInv y := by
        rw [← xb ht₁_mem]
        exact xp (xt ht₁_mem) hy hfy
      have : t - ε / 2 ≤ t₁ := le_max_right _ _; linarith
  have hhigh : ∃ δ₂ > 0, ∀ y ∈ Icc 0 (log 2), y < x + δ₂ → halfCoordInv y < t + ε := by
    rcases eq_or_lt_of_le ht.2 with heq | hlt'
    · refine ⟨1, one_pos, fun y hy _ => ?_⟩
      linarith [(qs hy).2]
    · set t₂ := min 1 (t + ε / 2)
      have ht₂_mem : t₂ ∈ Icc (1 / 2) 1 :=
        ⟨le_min (by norm_num) (by linarith [ht.1]), min_le_left _ _⟩
      have ht₂_gt : t < t₂ := lt_min hlt' (by linarith)
      have hft₂ : x < halfCoordMap t₂ := by
        rw [← zm hx]; exact xi ht ht₂_mem ht₂_gt
      refine ⟨halfCoordMap t₂ - x, sub_pos.mpr hft₂, fun y hy hdy => ?_⟩
      have hfy : y < halfCoordMap t₂ := by linarith
      have hlt : halfCoordInv y < t₂ := by
        rw [← xb ht₂_mem]
        exact xp hy (xt ht₂_mem) hfy
      have : t₂ ≤ t + ε / 2 := min_le_right _ _; linarith
  rcases hlow with ⟨δ₁, hδ₁, H₁⟩; rcases hhigh with ⟨δ₂, hδ₂, H₂⟩
  refine ⟨min δ₁ δ₂, lt_min hδ₁ hδ₂, fun y hy hdist => ?_⟩
  rw [Real.dist_eq, abs_lt] at hdist ⊢
  exact ⟨by linarith [H₁ y hy (by linarith [min_le_left δ₁ δ₂])],
    by linarith [H₂ y hy (by linarith [min_le_right δ₁ δ₂])]⟩

private lemma zgp {x : ℝ} (hx : x ∈ Ioo 0 (log 2)) : HasDerivAt halfCoordInv
      (1 / log (2 * halfCoordInv x / (2 * halfCoordInv x - 1))) x := by
  set t := halfCoordInv x; have ht : t ∈ Ioo (1 / 2) 1 := qx hx
  set L := log (2 * t / (2 * t - 1)); have hL : 0 < L := xe ht.1
  rw [hasDerivAt_iff_tendsto_slope]
  have hF := (hasDerivAt_iff_tendsto_slope.mp (zgq ht.1))
  have hinv_cont : ContinuousAt halfCoordInv x :=
    (vs x ⟨hx.1.le, hx.2.le⟩).continuousAt (Icc_mem_nhds hx.1 hx.2)
  have hmaps : Tendsto halfCoordInv (nhdsWithin x {x}ᶜ) (nhdsWithin t {t}ᶜ) := by
    rw [tendsto_nhdsWithin_iff]
    refine ⟨hinv_cont.continuousWithinAt, ?_⟩
    filter_upwards [nhdsWithin_le_nhds (Ioo_mem_nhds hx.1 hx.2), self_mem_nhdsWithin] with y hy hne
    rw [mem_compl_singleton_iff] at hne ⊢; intro heq
    apply hne
    exact xp.injOn ⟨hy.1.le, hy.2.le⟩ ⟨hx.1.le, hx.2.le⟩ heq
  have hcomp : Tendsto (fun y => (halfCoordMap (halfCoordInv y) - halfCoordMap t) /
      (halfCoordInv y - t)) (nhdsWithin x {x}ᶜ) (nhds L) := by
    simpa only [Function.comp_def, slope_def_field] using hF.comp hmaps
  have hinv_t := hcomp.inv₀ (ne_of_gt hL); rw [one_div]
  refine hinv_t.congr' ?_
  filter_upwards [nhdsWithin_le_nhds (Ioo_mem_nhds hx.1 hx.2)] with y hy
  simp only [slope_def_field, t]
  rw [zm ⟨hy.1.le, hy.2.le⟩, zm ⟨hx.1.le, hx.2.le⟩, inv_div]

private lemma zfd {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1 / 2) :
    IsJointPMF (symErasurePMF p) := by
  refine ⟨fun ab => ?_, ?_⟩
  · unfold symErasurePMF
    split_ifs <;> linarith
  · rw [Fintype.sum_prod_type]
    simp only [Fin.sum_univ_two, Fin.isValue, symErasurePMF]
    simp only [Prod.mk.injEq, Fin.zero_ne_one, one_ne_zero, and_self, and_false,
      false_and, ↓reduceIte]
    ring

private lemma wi (p : ℝ) : symErasurePMF p (0, 0) = 0 ∧ symErasurePMF p (1, 0) = p ∧
    symErasurePMF p (0, 1) = p ∧ symErasurePMF p (1, 1) = 1 - 2 * p := by
  refine ⟨by simp [symErasurePMF], by simp [symErasurePMF],
    by simp [symErasurePMF], by simp [symErasurePMF]⟩

private lemma zhd {p : ℝ} (hp0 : 0 ≤ p) :
    mutualInfo (symErasurePMF p) = symErasureInfo p := by
  rcases wi p with ⟨h00, h10, h01, h11⟩
  unfold mutualInfo shannonEntropy symErasureInfo binaryEntropy; rw [Fintype.sum_prod_type]
  simp only [Fin.sum_univ_two, Fin.isValue, h00, h10, h01, h11, zero_add, qt]
  have hrhs : p + (1 - 2 * p) = 1 - p := by ring
  rw [hrhs]
  have h2p : entropyTerm (2 * p) = 2 * entropyTerm p - 2 * p * log 2 := by
    rw [zy (by norm_num) hp0]; unfold entropyTerm; ring
  linarith

private lemma vy : halfErasurePMF (0, 0) = 0 ∧ halfErasurePMF (1, 0) = 1 / 2 ∧
    halfErasurePMF (0, 1) = 1 / 2 ∧ halfErasurePMF (1, 1) = 0 := by
  rcases wi (1 / 2) with ⟨h00, h10, h01, h11⟩; unfold halfErasurePMF
  exact ⟨h00, h10, h01, by linarith⟩

private lemma vq : IsJointPMF halfErasurePMF :=
  zfd (by norm_num) le_rfl

private lemma vh : IsMutuallyDeterministic halfErasurePMF := by
  rcases vy with ⟨h00, _, _, h11⟩
  refine ⟨fun a b₁ b₂ h1 h2 => ?_, fun b a₁ a₂ h1 h2 => ?_⟩
  · fin_cases a <;> fin_cases b₁ <;> fin_cases b₂ <;>
      first | rfl | (exfalso; simp only [Fin.zero_eta, Fin.mk_one, h00, h11] at h1 h2; linarith)
  · fin_cases b <;> fin_cases a₁ <;> fin_cases a₂ <;>
      first | rfl | (exfalso; simp only [Fin.zero_eta, Fin.mk_one, h00, h11] at h1 h2; linarith)

private lemma hal9 :
    firstMarginal halfErasurePMF 0 = 1 / 2 ∧ firstMarginal halfErasurePMF 1 = 1 / 2 := by
  rcases vy with ⟨h00, h10, h01, h11⟩; unfold firstMarginal
  simp [Fin.sum_univ_two, h00, h10, h01, h11]

private lemma zhy : shannonEntropy (firstMarginal halfErasurePMF) = log 2 := by
  rcases hal9 with ⟨h0, h1⟩; unfold shannonEntropy
  rw [Fin.sum_univ_two, h0, h1, xu]; ring

private lemma zhb : mutualInfo halfErasurePMF = log 2 := by
  rw [vp vq.1 vh,
    zhy]

private lemma zgz {α β : ℝ} (hα : α ≤ 1) (hβ : β ≤ 1) (hαβ : α * β ≤ 1 / 2) :
    0 ≤ 3 / 2 - α - β := by
  have hid : 3 / 2 - α - β = (1 - α) * (1 - β) + (1 / 2 - α * β) := by ring
  rw [hid]; nlinarith

private lemma xo {α β : ℝ} (hα : α ≤ 1) (hβ : β ≤ 1) (hαβ : α * β < 1 / 2) :
    0 < 3 / 2 - α - β := by
  have hid : 3 / 2 - α - β = (1 - α) * (1 - β) + (1 / 2 - α * β) := by ring
  rw [hid]; nlinarith

private lemma kl {α β : ℝ} (hα : α ∈ Icc (1 / 2) 1) (hβ : β ∈ Icc (1 / 2) 1)
    (hαβ : α * β ≤ 1 / 2) :
    IsJointPMF (halfFourAtomPMF α β) ∧ HasBaseMarginal halfErasurePMF (halfFourAtomPMF α β) ∧
    ingletonTriple (halfFourAtomPMF α β) =
      (halfCoordMap β, halfCoordMap α, halfEnvelopeFormula α β) := by
  have hs0 := zgz hα.2 hβ.2 hαβ
  have hP : IsJointPMF (halfFourAtomPMF α β) :=
    ⟨fun _ => by unfold halfFourAtomPMF; split_ifs <;> linarith [hα.1, hβ.1],
      by simp [Fintype.sum_prod_type, Fin.sum_univ_two, halfFourAtomPMF]; ring⟩
  have hM : HasBaseMarginal halfErasurePMF (halfFourAtomPMF α β) := by
    rcases vy with ⟨h00, h10, h01, h11⟩; rintro ⟨a, b⟩
    fin_cases a <;> fin_cases b <;>
      (simp only [Fin.zero_eta, Fin.mk_one, Fintype.sum_prod_type, Fin.sum_univ_two, Fin.isValue,
        halfFourAtomPMF, Prod.mk.injEq, Fin.zero_ne_one, one_ne_zero, and_self, and_false,
        false_and, ↓reduceIte, h00, h10, h01, h11]; ring)
  have hd : ∀ (F : Fin 2 × Fin 2 × Fin 2 → ℝ),
      (∀ ab : Fin 2 × Fin 2, (∑ c, F (ab.1, ab.2, c)) = halfErasurePMF ab) → (∀ ω, 0 ≤ F ω) →
      condMutualInfo F = shannonEntropy (fun ac : Fin 2 × Fin 2 => ∑ b, F (ac.1, b, ac.2)) -
        shannonEntropy (fun c => ∑ ab : Fin 2 × Fin 2, F (ab.1, ab.2, c)) := fun F hF hn =>
    kz hn (by
      rw [show (fun ab : Fin 2 × Fin 2 => ∑ c, F (ab.1, ab.2, c)) = halfErasurePMF from funext hF]
      exact vh)
  have f1 : 3 / 2 - α - β + (α - 1 / 2) = 1 - β := by ring
  have f2 : β - 1 / 2 + 1 / 2 = β := by ring
  have f3 : 3 / 2 - α - β + (β - 1 / 2) = 1 - α := by ring
  have f4 : α - 1 / 2 + 1 / 2 = α := by ring
  refine ⟨hP, hM, by
    unfold ingletonTriple; refine Prod.ext ?_ (Prod.ext ?_ ?_)
    · rw [hd (fun q => ∑ d, halfFourAtomPMF α β (q.1, q.2.1, q.2.2, d))
        (fun ab => (Fintype.sum_prod_type _).symm.trans (hM ab))
        fun _ => sum_nonneg fun _ _ => hP.1 _]
      simp only [shannonEntropy, halfCoordMap, Fintype.sum_prod_type, Fin.sum_univ_two, Fin.isValue,
        halfFourAtomPMF, Prod.mk.injEq, Fin.zero_ne_one, one_ne_zero, and_self, and_false,
        false_and, ↓reduceIte, add_zero, zero_add, f1, f2, qt]; ring
    · rw [hd (fun q => ∑ c, halfFourAtomPMF α β (q.1, q.2.1, c, q.2.2))
        (fun ab => sum_comm.trans ((Fintype.sum_prod_type _).symm.trans (hM ab)))
        fun _ => sum_nonneg fun _ _ => hP.1 _]
      simp only [shannonEntropy, halfCoordMap, Fintype.sum_prod_type, Fin.sum_univ_two, Fin.isValue,
        halfFourAtomPMF, Prod.mk.injEq, Fin.zero_ne_one, one_ne_zero, and_self, and_false,
        false_and, ↓reduceIte, add_zero, zero_add, f3, f4, qt]; ring
    · simp only [mutualInfo, shannonEntropy, halfEnvelopeFormula, if_pos hαβ, binaryEntropy,
        Fintype.sum_prod_type, Fin.sum_univ_two, Fin.isValue, halfFourAtomPMF, Prod.mk.injEq,
        Fin.zero_ne_one, one_ne_zero, and_self, and_false, false_and, ↓reduceIte, add_zero,
        zero_add, f1, f2, f3, f4]; ring⟩

private lemma zgx (α β : ℝ) (ω : Fin 2 × Fin 2 × Fin 2 × Fin 2) :
    halfDualFourAtomPMF α β ω = halfFourAtomPMF α β (1 - ω.1, 1 - ω.2.1, ω.2.2.1, ω.2.2.2) := by
  rcases ω with ⟨a, b, c, d⟩
  fin_cases a <;> fin_cases b <;> fin_cases c <;> fin_cases d <;>
    simp [halfDualFourAtomPMF, halfFourAtomPMF]

private lemma zgt {α β : ℝ} (hα : α ∈ Icc (1 / 2) 1) (hβ : β ∈ Icc (1 / 2) 1)
    (hαβ : α * β ≤ 1 / 2) :
    IsJointPMF (halfDualFourAtomPMF α β) ∧
      HasBaseMarginal halfErasurePMF (halfDualFourAtomPMF α β) ∧
    ingletonTriple (halfDualFourAtomPMF α β) =
      (halfCoordMap β, halfCoordMap α, halfEnvelopeFormula α β) := by
  rcases kl hα hβ hαβ with ⟨hP, hM, htr⟩
  let sw : Fin 2 ≃ Fin 2 := Equiv.swap 0 1
  have hsw : ∀ ω, halfDualFourAtomPMF α β ω =
      halfFourAtomPMF α β (sw ω.1, sw ω.2.1, ω.2.2.1, ω.2.2.2) := fun ⟨a, b, c, d⟩ =>
    (zgx α β (a, b, c, d)).trans
      (by congr 2 <;> [fin_cases a <;> rfl; fin_cases b <;> rfl])
  have hse : ∀ ab, halfErasurePMF (sw ab.1, sw ab.2) = halfErasurePMF ab := fun ⟨a, b⟩ => by
    rcases vy with ⟨v0, v1, v2, v3⟩
    fin_cases a <;> fin_cases b <;> simp [sw, v0, v1, v2, v3]
  refine ⟨⟨fun ω => (hsw ω).symm ▸ hP.1 _, (Fintype.sum_equiv
      (sw.prodCongr (sw.prodCongr (Equiv.refl _))) _ _ hsw).trans hP.2⟩,
    fun ab => (sum_congr rfl fun cd _ => hsw (ab.1, ab.2, cd.1, cd.2)).trans
      ((hM _).trans (hse ab)), ?_⟩
  have hq : halfDualFourAtomPMF α β = fun ω =>
      halfFourAtomPMF α β (sw ω.1, sw ω.2.1, ω.2.2.1, ω.2.2.2) := funext hsw
  rw [hq, ← htr]; exact zem sw sw _

private lemma kf (α β : ℝ) :
    halfEnvelopeFormula α β = halfEnvelopeFormula β α := by
  unfold halfEnvelopeFormula; rw [mul_comm α β]; split_ifs
  · have h : 3 / 2 - α - β = 3 / 2 - β - α := by ring
    rw [h]; ring
  · rfl

private lemma vu (x y : ℝ) :
    halfEnvelopeSurface x y = halfEnvelopeSurface y x :=
  kf _ _

private lemma zco {α β : ℝ} (hα : α ∈ Icc (1 / 2) 1)
    (hβ : β ∈ Icc (1 / 2) 1) (hαβ : α * β = 1 / 2) :
    binaryEntropy α + binaryEntropy β - (entropyTerm (3 / 2 - α - β) + entropyTerm (α - 1 / 2) +
        entropyTerm (β - 1 / 2) + entropyTerm (1 / 2)) = 0 := by
  have h1 : 3 / 2 - α - β = (1 - α) * (1 - β) := by linarith
  have h2 : α - 1 / 2 = α * (1 - β) := by linarith
  have h3 : β - 1 / 2 = (1 - α) * β := by linarith
  have h4 : (1 / 2 : ℝ) = α * β := hαβ.symm; have hα0 : 0 ≤ α := by linarith [hα.1]
  have hβ0 : 0 ≤ β := by linarith [hβ.1]
  have h1α : 0 ≤ 1 - α := by linarith [hα.2]
  have h1β : 0 ≤ 1 - β := by linarith [hβ.2]
  rw [h1, h2, h3, h4, zy h1α h1β, zy hα0 h1β, zy h1α hβ0, zy hα0 hβ0]
  unfold binaryEntropy; ring

private lemma hal6 {α β : ℝ} (hα : α ∈ Icc (1 / 2) 1)
    (hβ : β ∈ Icc (1 / 2) 1) :
    (halfCoordMap β, halfCoordMap α, halfEnvelopeFormula α β) ∈ ingletonRegion halfErasurePMF := by
  by_cases hle : α * β ≤ 1 / 2
  · rcases kl hα hβ hle with ⟨hP, hM, htr⟩
    exact ⟨Fin 2, Fin 2, inferInstance, inferInstance, halfFourAtomPMF α β, hP, hM, htr⟩
  · have hgt : 1 / 2 < α * β := lt_of_not_ge hle
    have hαpos : 0 < α := by linarith [hα.1]
    set β₀ := 1 / (2 * α)
    have hβ₀_mem : β₀ ∈ Icc (1 / 2) 1 := by
      refine ⟨?_, ?_⟩
      · simp only [β₀]
        rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith [hα.2]
      · simp only [β₀]
        rw [div_le_one (by linarith)]; linarith [hα.1]
    have hprod : α * β₀ = 1 / 2 := by
      simp only [β₀]; have hne : α ≠ 0 := ne_of_gt hαpos; field_simp
    have hβ₀_le : β₀ ≤ β := by
      simp only [β₀]; rw [div_le_iff₀ (by linarith)]; linarith
    rcases kl hα hβ₀_mem hprod.le with ⟨hP, hM, htr⟩
    have hmem₀ : (halfCoordMap β₀, halfCoordMap α, 0) ∈ ingletonRegion halfErasurePMF := by
      have hz : halfEnvelopeFormula α β₀ = 0 := by
        unfold halfEnvelopeFormula; rw [if_pos hprod.le]
        exact zco hα hβ₀_mem hprod
      rw [hz] at htr
      exact ⟨Fin 2, Fin 2, inferInstance, inferInstance, halfFourAtomPMF α β₀, hP, hM, htr⟩
    have hz' : halfEnvelopeFormula α β = 0 := by
      unfold halfEnvelopeFormula; exact if_neg hle
    rw [hz']
    refine wk vq hmem₀
      (xi.monotoneOn hβ₀_mem hβ hβ₀_le) ?_ le_rfl ?_ le_rfl
    · rw [zhb]
      exact (xt hβ).2
    · rw [zhb]
      exact (xt hα).2

private lemma jg {α β : ℝ} (hα : α ∈ Icc (1 / 2) 1)
    (hβ : β ∈ Icc (1 / 2) 1) : 0 ≤ halfEnvelopeFormula α β :=
  (xs (hal6 hα hβ)).2.2

private lemma xz {α β : ℝ} (hα : α ∈ Icc (1 / 2) 1)
    (hβ : β ∈ Icc (1 / 2) 1) :
    halfEnvelopeFormula α β = 0 ↔ 1 / 2 ≤ α * β := by
  constructor
  · intro hz
    by_contra hlt'
    have hlt : α * β < 1 / 2 := lt_of_not_ge hlt'
    rcases kl hα hβ hlt.le with ⟨hP, _, htr⟩
    set W : Fin 2 × Fin 2 → ℝ := fun cd =>
      ∑ ab : Fin 2 × Fin 2, halfFourAtomPMF α β (ab.1, ab.2, cd.1, cd.2)
    have hW : IsJointPMF W := ⟨fun _ => sum_nonneg fun _ _ => hP.1 _, by
      simp only [W]; rw [sum_comm, Fintype.sum_prod_type]
      simp_rw [Fintype.sum_prod_type]; rw [zo, hP.2]⟩
    have hmi0 : mutualInfo W = 0 := by
      have h3 := (Prod.mk.inj (Prod.mk.inj htr).2).2; exact h3.trans hz
    have hind := (xw hW).mp hmi0 1 1
    have hw11 : W (1, 1) = 1 / 2 := by
      simp [W, Fintype.sum_prod_type, Fin.sum_univ_two, halfFourAtomPMF]
    have hu1 : (∑ d : Fin 2, W (1, d)) = β := by
      simp only [W, Fintype.sum_prod_type, Fin.sum_univ_two, Fin.isValue, halfFourAtomPMF,
        Prod.mk.injEq, Fin.zero_ne_one, one_ne_zero, and_self, and_false, false_and, ↓reduceIte]
      ring
    have hv1 : (∑ c : Fin 2, W (c, 1)) = α := by
      simp only [W, Fintype.sum_prod_type, Fin.sum_univ_two, Fin.isValue, halfFourAtomPMF,
        Prod.mk.injEq, Fin.zero_ne_one, one_ne_zero, and_self, and_false, false_and, ↓reduceIte]
      ring
    rw [hw11, hu1, hv1] at hind; linarith
  · intro hge
    unfold halfEnvelopeFormula; split_ifs with hle
    · exact zco hα hβ (le_antisymm hle hge)
    · rfl

private lemma wz {α β : ℝ} (hα : α ∈ Icc (1 / 2) 1)
    (hβ : β ∈ Icc (1 / 2) 1) :
    0 < halfEnvelopeFormula α β ↔ α * β < 1 / 2 := by
  rw [lt_iff_le_and_ne, ne_comm, ne_eq, xz hα hβ, not_le]
  exact ⟨fun h => h.2, fun h => ⟨jg hα hβ, h⟩⟩

private lemma vv {β : ℝ} (hβ : β ∈ Icc (1 / 2) 1) :
    halfEnvelopeFormula (1 / 2) β = log 2 - halfCoordMap β := by
  have hle : (1 / 2 : ℝ) * β ≤ 1 / 2 := by linarith [hβ.2]
  unfold halfEnvelopeFormula halfCoordMap binaryEntropy
  rw [if_pos hle, show (3 / 2 : ℝ) - 1 / 2 - β = 1 - β by ring,
    show (1 / 2 : ℝ) - 1 / 2 = 0 by norm_num, show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num,
    qt, xu]
  ring

private lemma zcm {α : ℝ} (hα : α ∈ Icc (1 / 2) 1) :
    halfEnvelopeFormula α (1 / 2) = log 2 - halfCoordMap α := by
  rw [kf, vv hα]

private lemma zdf :
    ContinuousOn (fun p : ℝ × ℝ => halfEnvelopeFormula p.1 p.2)
      (Icc (1 / 2) 1 ×ˢ Icc (1 / 2) 1) := by
  set S := Icc (1 / 2 : ℝ) 1 ×ˢ Icc (1 / 2 : ℝ) 1; set A := {p : ℝ × ℝ | p ∈ S ∧ p.1 * p.2 ≤ 1 / 2}
  set B := {p : ℝ × ℝ | p ∈ S ∧ 1 / 2 ≤ p.1 * p.2}
  set raw : ℝ × ℝ → ℝ := fun p => binaryEntropy p.1 + binaryEntropy p.2 -
      (entropyTerm (3 / 2 - p.1 - p.2) + entropyTerm (p.1 - 1 / 2) +
        entropyTerm (p.2 - 1 / 2) + entropyTerm (1 / 2))
  have hrawA : ContinuousOn raw A := by
    have hb1 : ContinuousOn (fun p : ℝ × ℝ => binaryEntropy p.1) A :=
      zcu.comp continuousOn_fst (fun p hp => ⟨by linarith [hp.1.1.1], hp.1.1.2⟩)
    have hb2 : ContinuousOn (fun p : ℝ × ℝ => binaryEntropy p.2) A :=
      zcu.comp continuousOn_snd (fun p hp => ⟨by linarith [hp.1.2.1], hp.1.2.2⟩)
    have he1 : ContinuousOn (fun p : ℝ × ℝ => entropyTerm (3 / 2 - p.1 - p.2)) A :=
      xn.comp (((continuousOn_const (c := (3 /
        2 : ℝ))).sub continuousOn_fst).sub continuousOn_snd)
        (fun p hp => zgz hp.1.1.2 hp.1.2.2 hp.2)
    have he2 : ContinuousOn (fun p : ℝ × ℝ => entropyTerm (p.1 - 1 / 2)) A :=
      xn.comp (continuousOn_fst.sub continuousOn_const)
        (fun p hp => sub_nonneg.mpr hp.1.1.1)
    have he3 : ContinuousOn (fun p : ℝ × ℝ => entropyTerm (p.2 - 1 / 2)) A :=
      xn.comp (continuousOn_snd.sub continuousOn_const)
        (fun p hp => sub_nonneg.mpr hp.1.2.1)
    exact (hb1.add hb2).sub (((he1.add he2).add he3).add continuousOn_const)
  have hcontA : ContinuousOn (fun p : ℝ × ℝ => halfEnvelopeFormula p.1 p.2) A :=
    hrawA.congr fun p hp => if_pos hp.2
  have hcontB : ContinuousOn (fun p : ℝ × ℝ => halfEnvelopeFormula p.1 p.2) B :=
    (continuousOn_const (c := (0 : ℝ))).congr fun p hp =>
      (xz hp.1.1 hp.1.2).mpr hp.2
  have hclS : IsClosed S := isClosed_Icc.prod isClosed_Icc
  have hclA : IsClosed A := hclS.inter (isClosed_le (continuous_fst.mul continuous_snd)
    continuous_const)
  have hclB : IsClosed B := hclS.inter (isClosed_le continuous_const
    (continuous_fst.mul continuous_snd))
  intro p hp
  by_cases h1 : p.1 * p.2 < 1 / 2
  · have hnotB : p ∉ B := fun hB => by linarith [hB.2]
    refine (hcontA p ⟨hp, h1.le⟩).mono_of_mem_nhdsWithin ?_
    filter_upwards [self_mem_nhdsWithin,
      nhdsWithin_le_nhds (hclB.isOpen_compl.mem_nhds hnotB)] with q hqS hqB
    refine ⟨hqS, le_of_not_gt fun hgt => hqB ⟨hqS, hgt.le⟩⟩
  · by_cases h2 : 1 / 2 < p.1 * p.2
    · have hnotA : p ∉ A := fun hA => by linarith [hA.2]
      refine (hcontB p ⟨hp, h2.le⟩).mono_of_mem_nhdsWithin ?_
      filter_upwards [self_mem_nhdsWithin,
        nhdsWithin_le_nhds (hclA.isOpen_compl.mem_nhds hnotA)] with q hqS hqA
      refine ⟨hqS, le_of_not_gt fun hlt => hqA ⟨hqS, hlt.le⟩⟩
    · have heq : p.1 * p.2 = 1 / 2 := by linarith
      have hunion : S = A ∪ B := by
        ext q; simp only [A, B, mem_union, mem_ofPred]
        exact ⟨fun hq => (le_total (q.1 * q.2) (1 / 2)).imp (fun h => ⟨hq, h⟩)
          (fun h => ⟨hq, h⟩), fun h => h.elim And.left And.left⟩
      rw [ContinuousWithinAt, hunion, nhdsWithin_union]
      exact tendsto_sup.mpr ⟨hcontA p ⟨hp, heq.le⟩, hcontB p ⟨hp, heq.ge⟩⟩

private lemma ke :
    ContinuousOn (fun q : ℝ × ℝ => halfEnvelopeSurface q.1 q.2)
      (Icc 0 (log 2) ×ˢ Icc 0 (log 2)) := by
  refine zdf.comp
    ((vs.comp continuousOn_snd (fun _ hq => hq.2)).prodMk
      (vs.comp continuousOn_fst (fun _ hq => hq.1))) ?_
  intro q hq; exact ⟨qs hq.2, qs hq.1⟩

private noncomputable def qy (α β : ℝ) : ℝ :=
  log (β * (3 / 2 - α - β) / ((1 - β) * (β - 1 / 2))) / log (2 * β / (2 * β - 1))

private noncomputable def qv (α β : ℝ) : ℝ := qy β α

private noncomputable def vm (α β : ℝ) : ℝ :=
  (β - 1 / 2) / ((1 - α) * (3 / 2 - α - β) * log (2 * α / (2 * α - 1)) ^ 2) +
    log ((1 - α) / (3 / 2 - α - β)) / (α * (2 * α - 1) * log (2 * α / (2 * α - 1)) ^ 3)

private lemma va {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1) (hβ : β ∈ Ioo (1 / 2) 1)
    (hαβ : α * β < 1 / 2) : qy α β ∈ Ioo 0 1 := by
  have hs : 0 < 3 / 2 - α - β := xo hα.2.le hβ.2.le hαβ
  have hD : 0 < log (2 * β / (2 * β - 1)) := xe hβ.1
  have hden : 0 < (1 - β) * (β - 1 / 2) := mul_pos (by linarith [hβ.2]) (by linarith [hβ.1])
  have hgt1 : 1 < β * (3 / 2 - α - β) / ((1 - β) * (β - 1 / 2)) := by
    rw [one_lt_div hden]
    have hid : β * (3 / 2 - α - β) - (1 - β) * (β - 1 / 2) = 1 / 2 - α * β := by ring
    linarith
  have hltD : β * (3 / 2 - α - β) / ((1 - β) * (β - 1 / 2)) < 2 * β / (2 * β - 1) := by
    have h2 : 0 < 2 * β - 1 := by linarith [hβ.1]
    rw [div_lt_div_iff₀ hden h2]
    have hid : 2 * β * ((1 - β) * (β - 1 / 2)) - β * (3 / 2 - α - β) * (2 * β - 1) =
        β * (2 * β - 1) * (α - 1 / 2) := by ring
    have hpos : 0 < β * (2 * β - 1) * (α - 1 / 2) :=
      mul_pos (mul_pos (by linarith [hβ.1]) h2) (by linarith [hα.1])
    linarith
  unfold qy
  refine ⟨div_pos (log_pos hgt1) hD, (div_lt_one hD).mpr ?_⟩
  exact log_lt_log (lt_trans zero_lt_one hgt1) hltD

private lemma kt {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1) (hβ : β ∈ Ioo (1 / 2) 1)
    (hαβ : α * β < 1 / 2) : qv α β ∈ Ioo 0 1 :=
  va hβ hα (by linarith)

private lemma jd {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1) (hβ : β ∈ Ioo (1 / 2) 1)
    (hαβ : α * β < 1 / 2) :
    qy α β = 1 + log ((3 / 2 - α - β) / (1 - β)) / log (2 * β / (2 * β - 1)) := by
  have hs : 0 < 3 / 2 - α - β := xo hα.2.le hβ.2.le hαβ
  have hD : 0 < log (2 * β / (2 * β - 1)) := xe hβ.1
  have h1β : 0 < 1 - β := by linarith [hβ.2]
  have hb2 : 0 < β - 1 / 2 := by linarith [hβ.1]
  have hβ0 : 0 < β := by linarith [hβ.1]
  have hprod : β * (3 / 2 - α - β) / ((1 - β) * (β - 1 / 2)) =
      (2 * β / (2 * β - 1)) * ((3 / 2 - α - β) / (1 - β)) := by
    have h1 : 1 - β ≠ 0 := ne_of_gt h1β; have h2 : β - 1 / 2 ≠ 0 := ne_of_gt hb2
    have h3 : 2 * β - 1 ≠ 0 := by linarith
    field_simp
  unfold qy
  rw [hprod, log_mul (ne_of_gt (div_pos (by linarith) (by linarith)))
    (ne_of_gt (div_pos hs h1β)), add_div, div_self (ne_of_gt hD)]

private lemma zbr {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1) (hβ : β ∈ Ioo (1 / 2) 1)
    (hαβ : α * β < 1 / 2) : 0 < vm α β := by
  have hs : 0 < 3 / 2 - α - β := xo hα.2.le hβ.2.le hαβ
  have hD : 0 < log (2 * α / (2 * α - 1)) := xe hα.1
  have h1α : 0 < 1 - α := by linarith [hα.2]
  have h2α : 0 < 2 * α - 1 := by linarith [hα.1]
  have hα0 : 0 < α := by linarith [hα.1]
  have hlog : 0 < log ((1 - α) / (3 / 2 - α - β)) := by
    apply log_pos
    rw [one_lt_div hs]; linarith [hβ.1]
  unfold vm
  exact add_pos (div_pos (by linarith [hβ.1]) (by positivity))
    (div_pos hlog (by positivity))

private lemma zdp {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1) (hβ : β ∈ Ioo (1 / 2) 1)
    (hαβ : α * β < 1 / 2) :
    ContinuousAt (fun p : ℝ × ℝ => qy p.1 p.2) (α, β) := by
  have hs : 0 < 3 / 2 - α - β := xo hα.2.le hβ.2.le hαβ
  have hD : log (2 * β / (2 * β - 1)) ≠ 0 := ne_of_gt (xe hβ.1)
  have hden : (1 - β) * (β - 1 / 2) ≠ 0 :=
    ne_of_gt (mul_pos (by linarith [hβ.2]) (by linarith [hβ.1]))
  have hnum : β * (3 / 2 - α - β) / ((1 - β) * (β - 1 / 2)) ≠ 0 :=
    ne_of_gt (div_pos (mul_pos (by linarith [hβ.1]) hs)
      (mul_pos (by linarith [hβ.2]) (by linarith [hβ.1])))
  have h2ne : 2 * β - 1 ≠ 0 := by linarith [hβ.1]
  have hqne : 2 * β / (2 * β - 1) ≠ 0 :=
    ne_of_gt (div_pos (by linarith [hβ.1]) (by linarith [hβ.1]))
  unfold qy
  have hc1 : ContinuousAt (fun p : ℝ × ℝ =>
      p.2 * (3 / 2 - p.1 - p.2) / ((1 - p.2) * (p.2 - 1 / 2))) (α, β) :=
    (continuousAt_snd.mul ((continuousAt_const.sub continuousAt_fst).sub continuousAt_snd)).div
      ((continuousAt_const.sub continuousAt_snd).mul (continuousAt_snd.sub continuousAt_const)) hden
  have hc2 : ContinuousAt (fun p : ℝ × ℝ => 2 * p.2 / (2 * p.2 - 1)) (α, β) :=
    (continuousAt_const.mul continuousAt_snd).div
      ((continuousAt_const.mul continuousAt_snd).sub continuousAt_const) h2ne
  exact (hc1.log hnum).div (hc2.log hqne) hD

private lemma zgl {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1) (hβ : β ∈ Ioo (1 / 2) 1)
    (hαβ : α * β < 1 / 2) :
    HasDerivAt (fun b => halfEnvelopeFormula α b) (-qy α β * log (2 * β / (2 * β - 1))) β := by
  have hs : 0 < 3 / 2 - α - β := xo hα.2.le hβ.2.le hαβ
  have hβ0 : 0 < β := by linarith [hβ.1]
  have h1β : 0 < 1 - β := by linarith [hβ.2]
  have hb2 : 0 < β - 1 / 2 := by linarith [hβ.1]
  have hα0 : 0 < α := by linarith [hα.1]
  have hev : (fun b => halfEnvelopeFormula α b) =ᶠ[nhds β]
      fun b => binaryEntropy α + binaryEntropy b -
        (entropyTerm (3 / 2 - α - b) + entropyTerm (α - 1 / 2) +
          entropyTerm (b - 1 / 2) + entropyTerm (1 / 2)) := by
    have hlt_b : β < (1 / 2) / α := (lt_div_iff₀ hα0).mpr (by linarith)
    filter_upwards [Iio_mem_nhds hlt_b] with b (hb : b < (1 / 2) / α)
    unfold halfEnvelopeFormula; exact if_pos (by have := (lt_div_iff₀ hα0).mp hb; linarith)
  have hd_bin := zey hβ0 hβ.2
  have hd_s := (xk hs).comp β ((hasDerivAt_id β).const_sub (3 / 2 - α))
  have hd_b := (xk hb2).comp β ((hasDerivAt_id β).sub_const (1 / 2 : ℝ))
  refine ((((hasDerivAt_const β (binaryEntropy α)).add hd_bin).sub
    ((((hd_s.add (hasDerivAt_const β (entropyTerm (α - 1 / 2)))).add hd_b).add
      (hasDerivAt_const β (entropyTerm (1 / 2)))))).congr_of_eventuallyEq hev).congr_deriv ?_
  unfold qy; have hD : log (2 * β / (2 * β - 1)) ≠ 0 := ne_of_gt (xe hβ.1)
  have hsimp : -(log (β * (3 / 2 - α - β) / ((1 - β) * (β - 1 / 2))) /
      log (2 * β / (2 * β - 1))) * log (2 * β / (2 * β - 1)) =
      -log (β * (3 / 2 - α - β) / ((1 - β) * (β - 1 / 2))) := by
    rw [neg_mul, div_mul_cancel₀ _ hD]
  rw [hsimp, log_div (ne_of_gt (mul_pos hβ0 hs)) (ne_of_gt (mul_pos h1β hb2)),
    log_mul (ne_of_gt hβ0) (ne_of_gt hs),
    log_mul (ne_of_gt h1β) (ne_of_gt hb2),
    log_div (ne_of_gt h1β) (ne_of_gt hβ0)]
  ring

private lemma zft : IsOpen {q : ℝ × ℝ | q.1 ∈ Ioo 0 (log 2) ∧ q.2 ∈ Ioo 0 (log 2) ∧
      halfCoordInv q.2 * halfCoordInv q.1 < 1 / 2} := by
  rw [isOpen_iff_mem_nhds]; intro q ⟨hq1, hq2, hprod⟩
  have hc1 : ContinuousAt (fun r : ℝ × ℝ => halfCoordInv r.1) q :=
    ((vs q.1 ⟨hq1.1.le, hq1.2.le⟩).continuousAt
      (Icc_mem_nhds hq1.1 hq1.2)).comp_of_eq continuousAt_fst rfl
  have hc2 : ContinuousAt (fun r : ℝ × ℝ => halfCoordInv r.2) q :=
    ((vs q.2 ⟨hq2.1.le, hq2.2.le⟩).continuousAt
      (Icc_mem_nhds hq2.1 hq2.2)).comp_of_eq continuousAt_snd rfl
  have hcm : ContinuousAt (fun r : ℝ × ℝ => halfCoordInv r.2 * halfCoordInv r.1) q := hc2.mul hc1
  filter_upwards [(isOpen_Ioo.prod isOpen_Ioo).mem_nhds ⟨hq1, hq2⟩,
    hcm.eventually (Iio_mem_nhds hprod)] with r ⟨hr1, hr2⟩ hrp
  exact ⟨hr1, hr2, hrp⟩

private lemma jh {x y : ℝ} (hx : x ∈ Ioo 0 (log 2))
    (hy : y ∈ Ioo 0 (log 2)) (hxy : halfCoordInv y * halfCoordInv x < 1 / 2) :
    HasDerivAt (fun u => halfEnvelopeSurface u y)
      (-qy (halfCoordInv y) (halfCoordInv x)) x := by
  set α := halfCoordInv y; set β := halfCoordInv x
  have hα : α ∈ Ioo (1 / 2) 1 := qx hy
  have hβ : β ∈ Ioo (1 / 2) 1 := qx hx
  refine ((zgl hα hβ hxy).comp x (zgp hx)).congr_deriv ?_
  have hD : log (2 * β / (2 * β - 1)) ≠ 0 := ne_of_gt (xe hβ.1)
  change -qy α β * log (2 * β / (2 * β - 1)) * (1 / log (2 * β / (2 * β - 1))) = -qy α β
  field_simp

private lemma jf {x y : ℝ} (hx : x ∈ Ioo 0 (log 2))
    (hy : y ∈ Ioo 0 (log 2)) (hxy : halfCoordInv y * halfCoordInv x < 1 / 2) :
    HasDerivAt (fun v => halfEnvelopeSurface x v)
      (-qv (halfCoordInv y) (halfCoordInv x)) y := by
  have h := jh hy hx (by linarith)
  simpa only [vu _ x, qv] using h

private lemma zez {F Fx : ℝ → ℝ → ℝ} {x y fy r : ℝ} (hr : 0 < r)
    (hFx : ∀ u v, |u - x| < r → |v - y| < r → HasDerivAt (fun w => F w v) (Fx u v) u)
    (hFx_cont : ContinuousAt (fun q : ℝ × ℝ => Fx q.1 q.2) (x, y))
    (hFy : HasDerivAt (fun v => F x v) fy y)
    {X Y : ℝ → ℝ} {t₀ dX dY : ℝ} (hX0 : X t₀ = x) (hY0 : Y t₀ = y)
    (hX : HasDerivAt X dX t₀) (hY : HasDerivAt Y dY t₀) :
    HasDerivAt (fun t => F (X t) (Y t)) (Fx x y * dX + fy * dY) t₀ := by
  have hmvt : ∀ {a b v}, a < b → (∀ w ∈ Icc a b, |w - x| < r) → |v - y| < r →
      ∃ ξ ∈ Ioo a b, F b v - F a v = Fx ξ v * (b - a) := fun hab hs hv => by
    obtain ⟨ξ, hξ, hsl⟩ := exists_hasDerivAt_eq_slope (F · _) (Fx · _) hab
      (fun w hw => (hFx w _ (hs w hw) hv).continuousAt.continuousWithinAt)
      (fun w hw => hFx w _ (hs w ⟨hw.1.le, hw.2.le⟩) hv)
    exact ⟨ξ, hξ, ((eq_div_iff (sub_pos.mpr hab).ne').mp hsl).symm⟩
  have hpt : ∀ {u v}, |u - x| < r → |v - y| < r →
      ∃ ξ, |ξ - x| ≤ |u - x| ∧ F u v - F x v = Fx ξ v * (u - x) := fun {u v} hu hv => by
    rcases lt_trichotomy u x with h | rfl | h
    · obtain ⟨ξ, hξ, he⟩ := hmvt h (fun w hw => abs_lt.mpr
        ⟨(abs_lt.mp hu).1.trans_le (by linarith [hw.1]), by linarith [hw.2, hr]⟩) hv
      exact ⟨ξ, by rw [abs_of_neg (by linarith [hξ.2]), abs_of_neg (by linarith)]; linarith [hξ.1],
        by linarith⟩
    · exact ⟨u, le_rfl, by simp⟩
    · obtain ⟨ξ, hξ, he⟩ := hmvt h (fun w hw => abs_lt.mpr
        ⟨by linarith [hw.1, hr], by linarith [hw.2, (abs_lt.mp hu).2]⟩) hv
      exact ⟨ξ, by rw [abs_of_pos (by linarith [hξ.1]), abs_of_pos (by linarith)]; linarith [hξ.2],
        he⟩
  have hξ_fn : ∀ t, ∃ ξ, |X t - x| < r → |Y t - y| < r →
      |ξ - x| ≤ |X t - x| ∧ F (X t) (Y t) - F x (Y t) = Fx ξ (Y t) * (X t - x) := fun t =>
    if h : |X t - x| < r ∧ |Y t - y| < r then
      let ⟨ξ, h1, h2⟩ := hpt h.1 h.2; ⟨ξ, fun _ _ => ⟨h1, h2⟩⟩
    else ⟨x, fun a b => (h ⟨a, b⟩).elim⟩
  choose ξ hξ using hξ_fn
  have hXev : ∀ {η}, 0 < η → ∀ᶠ t in nhds t₀, |X t - x| < η := fun hη => by
    simpa [Metric.mem_ball, Real.dist_eq, hX0] using
      hX.continuousAt.eventually (Metric.ball_mem_nhds _ hη)
  have hYev : ∀ {η}, 0 < η → ∀ᶠ t in nhds t₀, |Y t - y| < η := fun hη => by
    simpa [Metric.mem_ball, Real.dist_eq, hY0] using
      hY.continuousAt.eventually (Metric.ball_mem_nhds _ hη)
  have hξt : Tendsto (fun t => (ξ t, Y t)) (nhds t₀) (nhds (x, y)) :=
    Metric.tendsto_nhds.mpr fun ε hε => by
      filter_upwards [hXev (lt_min hr hε), hYev (lt_min hr hε)] with t hx' hy'
      rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq]
      exact max_lt ((hξ t (hx'.trans_le (min_le_left _ _)) (hy'.trans_le (min_le_left _
        _))).1.trans_lt
        (hx'.trans_le (min_le_right _ _))) (hy'.trans_le (min_le_right _ _))
  have hp1 : Tendsto (fun t => (F (X t) (Y t) - F x (Y t)) / (t - t₀))
      (nhdsWithin t₀ {t₀}ᶜ) (nhds (Fx x y * dX)) :=
    ((hFx_cont.tendsto.comp (hξt.mono_left nhdsWithin_le_nhds)).mul
      (hasDerivAt_iff_tendsto_slope.mp hX)).congr' (by
      filter_upwards [nhdsWithin_le_nhds (hXev hr), nhdsWithin_le_nhds (hYev hr)] with t a b
      dsimp only [Function.comp_def]
      rw [slope_def_field, hX0, ← mul_div_assoc, ← (hξ t a b).2])
  have hp2 : Tendsto (fun t => (F x (Y t) - F x y) / (t - t₀)) (nhdsWithin t₀ {t₀}ᶜ)
      (nhds (fy * dY)) :=
    (hasDerivAt_iff_tendsto_slope.mp ((hY0 ▸ hFy : HasDerivAt (F x) fy (Y t₀)).comp t₀ hY)).congr
      fun t => by simp only [Function.comp_def, slope_def_field, hY0]
  refine hasDerivAt_iff_tendsto_slope.mpr ((hp1.add hp2).congr fun t => ?_)
  simp only [slope_def_field, hX0, hY0, sub_div]; ring

private lemma vk {x : ℝ} (hx : x ∈ Ioo 0 (log 2)) :
    ContinuousAt halfCoordInv x :=
  (vs x ⟨hx.1.le, hx.2.le⟩).continuousAt (Icc_mem_nhds hx.1 hx.2)

private lemma zeo {x y : ℝ} (hx : x ∈ Ioo 0 (log 2))
    (hy : y ∈ Ioo 0 (log 2)) (hxy : halfCoordInv y * halfCoordInv x < 1 / 2) :
    ∃ r > 0, ∀ u v, |u - x| < r → |v - y| < r → u ∈ Ioo 0 (log 2) ∧ v ∈ Ioo 0 (log 2) ∧
        halfCoordInv v * halfCoordInv u < 1 / 2 := by
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp zft (x, y) ⟨hx, hy, hxy⟩
  refine ⟨r, hr, fun u v hu hv => hball (show dist (u, v) (x, y) < r from ?_)⟩
  rw [Prod.dist_eq]; exact max_lt (by rwa [Real.dist_eq]) (by rwa [Real.dist_eq])

private lemma wt {x y : ℝ} (hx : x ∈ Ioo 0 (log 2))
    (hy : y ∈ Ioo 0 (log 2)) (hxy : halfCoordInv y * halfCoordInv x < 1 / 2)
    {X Y : ℝ → ℝ} {t₀ dX dY : ℝ} (hX0 : X t₀ = x) (hY0 : Y t₀ = y)
    (hX : HasDerivAt X dX t₀) (hY : HasDerivAt Y dY t₀) :
    HasDerivAt (fun t => halfEnvelopeSurface (X t) (Y t))
      (-qy (halfCoordInv y) (halfCoordInv x) * dX -
        qv (halfCoordInv y) (halfCoordInv x) * dY) t₀ := by
  obtain ⟨r, hr, hbox⟩ := zeo hx hy hxy
  have hc1 : ContinuousAt (fun q : ℝ × ℝ => halfCoordInv q.1) (x, y) :=
    (vk hx).comp_of_eq continuousAt_fst rfl
  have hc2 : ContinuousAt (fun q : ℝ × ℝ => halfCoordInv q.2) (x, y) :=
    (vk hy).comp_of_eq continuousAt_snd rfl
  have hlc : ContinuousAt
      (fun q : ℝ × ℝ => -qy (halfCoordInv q.2) (halfCoordInv q.1)) (x, y) :=
    ((zdp (qx hy) (qx hx) hxy).comp_of_eq
      (hc2.prodMk hc1) rfl).neg
  exact (zez hr
    (fun u v hu hv => jh (hbox u v hu hv).1 (hbox u v hu hv).2.1
      (hbox u v hu hv).2.2)
    hlc (jf hx hy hxy) hX0 hY0 hX hY).congr_deriv (by ring)

private lemma zga {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1)
    (hβ : β ∈ Ioo (1 / 2) 1) (hαβ : α * β < 1 / 2) :
    HasDerivAt (fun a => -qv a β) (vm α β * log (2 * α / (2 * α - 1))) α := by
  have hs : 0 < 3 / 2 - α - β := xo hα.2.le hβ.2.le hαβ
  have h1α : 0 < 1 - α := by linarith [hα.2]
  have hD : 0 < log (2 * α / (2 * α - 1)) := xe hα.1
  have hβ0 : 0 < β := by linarith [hβ.1]
  have hev : (fun a => -qv a β) =ᶠ[nhds α]
      fun a => -1 - log ((3 / 2 - a - β) / (1 - a)) / log (2 * a / (2 * a - 1)) := by
    have hlt_a : α < (1 / 2) / β := (lt_div_iff₀ hβ0).mpr hαβ
    filter_upwards [Ioo_mem_nhds hα.1 (lt_min hα.2 hlt_a)] with a ha
    have ha1 : a < 1 := lt_of_lt_of_le ha.2 (min_le_left _ _)
    have ha2 : a * β < 1 / 2 := (lt_div_iff₀ hβ0).mp (lt_of_lt_of_le ha.2 (min_le_right _ _))
    unfold qv
    rw [jd hβ ⟨ha.1, ha1⟩ (by linarith), show 3 / 2 - β - a = 3 / 2 - a - β by ring]; ring
  have hevN : (fun a => log ((3 / 2 - a - β) / (1 - a))) =ᶠ[nhds α]
      fun a => log (3 / 2 - a - β) - log (1 - a) := by
    filter_upwards [Iio_mem_nhds hα.2, Iio_mem_nhds (show α < 3 / 2 - β by linarith)]
      with a (ha1 : a < 1) (ha2 : a < 3 / 2 - β)
    exact log_div (by linarith) (by linarith)
  have hdN1 := (hasDerivAt_log (ne_of_gt hs)).comp α
    (((hasDerivAt_id α).const_sub (3 / 2 : ℝ)).sub_const β)
  have hdN2 := (hasDerivAt_log (ne_of_gt h1α)).comp α ((hasDerivAt_id α).const_sub (1 : ℝ))
  have hdQ := ((hdN1.sub hdN2).congr_of_eventuallyEq hevN).div
    (zcs hα.1) (ne_of_gt hD)
  refine (((hasDerivAt_const α (-1 : ℝ)).sub hdQ).congr_of_eventuallyEq hev).congr_deriv ?_
  unfold vm
  have hlog_flip : log ((1 - α) / (3 / 2 - α - β)) = -log ((3 / 2 - α - β) / (1 - α)) := by
    rw [log_div (ne_of_gt h1α) (ne_of_gt hs), log_div (ne_of_gt hs) (ne_of_gt h1α)]; ring
  rw [hlog_flip]; have hs_ne : 3 / 2 - α - β ≠ 0 := ne_of_gt hs
  have h1_ne : 1 - α ≠ 0 := ne_of_gt h1α; have hD_ne : log (2 * α / (2 * α - 1)) ≠ 0 := ne_of_gt hD
  have hα_ne : α ≠ 0 := by linarith [hα.1]
  have h2_ne : 2 * α - 1 ≠ 0 := by linarith [hα.1]
  have hs2_ne : 3 - 2 * α - 2 * β ≠ 0 := by linarith
  rw [show (3 / 2 - α - β : ℝ) / (1 - α) = (3 - 2 * α - 2 * β) / (2 * (1 - α)) by
    field_simp]; field_simp; ring

private lemma zfy {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1)
    (hβ : β ∈ Ioo (1 / 2) 1) (hαβ : α * β < 1 / 2) :
    HasDerivAt (fun b => -qv α b) (1 / ((3 / 2 - α - β) * log (2 * α / (2 * α - 1)))) β := by
  have hs : 0 < 3 / 2 - α - β := xo hα.2.le hβ.2.le hαβ
  have h1α : 0 < 1 - α := by linarith [hα.2]
  have hD : 0 < log (2 * α / (2 * α - 1)) := xe hα.1
  have hα0 : 0 < α := by linarith [hα.1]
  have hev : (fun b => -qv α b) =ᶠ[nhds β]
      fun b => -1 - (log (3 / 2 - α - b) - log (1 - α)) / log (2 * α / (2 * α - 1)) := by
    have hlt_b : β < (1 / 2) / α := (lt_div_iff₀ hα0).mpr (by linarith)
    filter_upwards [Ioo_mem_nhds hβ.1 (lt_min hβ.2 hlt_b)] with b hb
    have hb1 : b < 1 := lt_of_lt_of_le hb.2 (min_le_left _ _)
    have hb2 : α * b < 1 / 2 := by
      have := (lt_div_iff₀ hα0).mp (lt_of_lt_of_le hb.2 (min_le_right _ _)); linarith
    have hsb : 0 < 3 / 2 - α - b := xo hα.2.le hb1.le hb2; unfold qv
    rw [jd ⟨hb.1, hb1⟩ hα (by linarith), show 3 / 2 - b - α = 3 / 2 - α - b by ring,
      log_div (ne_of_gt hsb) (ne_of_gt h1α)]
    ring
  have hds := (hasDerivAt_log (ne_of_gt hs)).comp β ((hasDerivAt_id β).const_sub (3 / 2 - α))
  refine (((hasDerivAt_const β (-1 : ℝ)).sub ((hds.sub_const (log (1 - α))).div_const
      (log (2 * α / (2 * α - 1))))).congr_of_eventuallyEq hev).congr_deriv ?_
  have hs_ne : 3 / 2 - α - β ≠ 0 := ne_of_gt hs
  have hD_ne : log (2 * α / (2 * α - 1)) ≠ 0 := ne_of_gt hD; field_simp; ring

private lemma zew {x y : ℝ} (hx : x ∈ Ioo 0 (log 2))
    (hy : y ∈ Ioo 0 (log 2)) (hxy : halfCoordInv y * halfCoordInv x < 1 / 2) :
    HasDerivAt (fun v => -qv (halfCoordInv v) (halfCoordInv x))
      (vm (halfCoordInv y) (halfCoordInv x)) y := by
  have hα := qx hy; have hβ := qx hx
  refine ((zga hα hβ hxy).comp y (zgp hy)).congr_deriv ?_
  have hD : log (2 * halfCoordInv y / (2 * halfCoordInv y - 1)) ≠ 0 :=
    ne_of_gt (xe hα.1)
  field_simp

private lemma zhj {x y : ℝ} (hx : x ∈ Ioo 0 (log 2))
    (hy : y ∈ Ioo 0 (log 2)) (hxy : halfCoordInv y * halfCoordInv x < 1 / 2) :
    HasDerivAt (fun u => -qv (halfCoordInv y) (halfCoordInv u))
      (1 / ((3 / 2 - halfCoordInv y - halfCoordInv x) *
        log (2 * halfCoordInv y / (2 * halfCoordInv y - 1)) *
        log (2 * halfCoordInv x / (2 * halfCoordInv x - 1)))) x := by
  have hα := qx hy; have hβ := qx hx
  refine ((zfy hα hβ hxy).comp x (zgp hx)).congr_deriv
    ?_
  field_simp

private lemma zgc {x y : ℝ} (hx : x ∈ Ioo 0 (log 2))
    (hy : y ∈ Ioo 0 (log 2)) (hxy : halfCoordInv y * halfCoordInv x < 1 / 2)
    {X Y dX dY : ℝ → ℝ} {ddX ddY : ℝ} (hX0 : X 0 = x) (hY0 : Y 0 = y) (hdX0 : dX 0 = 0)
    (hX : HasDerivAt X 0 0) (hY : HasDerivAt Y (dY 0) 0)
    (hdX : HasDerivAt dX ddX 0) (hdY : HasDerivAt dY ddY 0) :
    HasDerivAt (fun t => -qy (halfCoordInv (Y t)) (halfCoordInv (X t)) * dX t -
        qv (halfCoordInv (Y t)) (halfCoordInv (X t)) * dY t)
      (-qy (halfCoordInv y) (halfCoordInv x) * ddX -
        qv (halfCoordInv y) (halfCoordInv x) * ddY +
        vm (halfCoordInv y) (halfCoordInv x) * dY 0 ^ 2) 0 := by
  have hα := qx hy; have hβ := qx hx
  have hcg : ContinuousAt (fun t => -qy (halfCoordInv (Y t)) (halfCoordInv (X t))) 0 :=
    ((zdp hα hβ hxy).comp_of_eq
      (((vk hy).comp_of_eq hY.continuousAt hY0).prodMk
        ((vk hx).comp_of_eq hX.continuousAt hX0))
      (by simp [hX0, hY0])).neg
  have ht1 : HasDerivAt (fun t => -qy (halfCoordInv (Y t)) (halfCoordInv (X t)) * dX t)
      (-qy (halfCoordInv y) (halfCoordInv x) * ddX) 0 := hasDerivAt_iff_tendsto_slope.mpr
    (by
      have h1 : Tendsto (fun t => -qy (halfCoordInv (Y t)) (halfCoordInv (X t)))
          (nhdsWithin 0 {0}ᶜ) (nhds (-qy (halfCoordInv y) (halfCoordInv x))) :=
        hX0 ▸ hY0 ▸ hcg.tendsto.mono_left nhdsWithin_le_nhds
      exact (h1.mul (hasDerivAt_iff_tendsto_slope.mp hdX)).congr fun t => by
        simp only [slope_def_field, hdX0, mul_zero, sub_zero, div_eq_mul_inv]; ring)
  obtain ⟨r, hr, hbox⟩ := zeo hx hy hxy
  have hc1 : ContinuousAt (fun q : ℝ × ℝ => halfCoordInv q.1) (x, y) :=
    (vk hx).comp_of_eq continuousAt_fst rfl
  have hc2 : ContinuousAt (fun q : ℝ × ℝ => halfCoordInv q.2) (x, y) :=
    (vk hy).comp_of_eq continuousAt_snd rfl
  have hcl : ∀ {g : ℝ × ℝ → ℝ}, 1 / 2 < g (x, y) → ContinuousAt g (x, y) →
      ContinuousAt (fun q => log (2 * g q / (2 * g q - 1))) (x, y) := fun {g} hw hg =>
    ((continuousAt_const.mul hg).div ((continuousAt_const.mul hg).sub continuousAt_const)
      (show 2 * g (x, y) - 1 ≠ 0 by linarith)).log
      (div_pos (show 0 < 2 * g (x, y) by linarith) (show 0 < 2 * g (x, y) - 1 by linarith)).ne'
  have ht2 := (zez hr
    (fun u v a b => zhj (hbox u v a b).1 (hbox u v a b).2.1 (hbox u v a b).2.2)
    (continuousAt_const.div ((((continuousAt_const.sub hc2).sub hc1).mul (hcl hα.1 hc2)).mul
      (hcl hβ.1 hc1)) (mul_pos (mul_pos (xo hα.2.le hβ.2.le hxy)
        (xe hα.1)) (xe hβ.1)).ne')
    (zew hx hy hxy) hX0 hY0 hX hY).mul hdY
  exact ((ht1.add ht2).congr_of_eventuallyEq (Eventually.of_forall fun t => by
    dsimp only [Pi.add_apply, Pi.mul_apply]; ring)).congr_deriv
    (by rw [hX0, hY0]; ring)

private lemma zfx {x : ℝ} (hx : x ∈ Ioo 0 (log 2)) :
    StrictConvexOn ℝ (Icc 0 (halfCoordMap (1 / (2 * halfCoordInv x))))
      (fun y => halfEnvelopeSurface x y) := by
  set β := halfCoordInv x; have hβ : β ∈ Ioo (1 / 2) 1 := qx hx
  set α_max := 1 / (2 * β)
  have hαm : α_max ∈ Ioo (1 / 2) 1 := by
    refine ⟨?_, ?_⟩
    · have h2 := hβ.2; simp only [α_max]
      rw [div_lt_div_iff₀ (by norm_num) (by linarith [hβ.1])]; linarith
    · have h1 := hβ.1; simp only [α_max]
      rw [div_lt_one (by linarith)]; linarith
  set ym := halfCoordMap α_max
  have hym : ym ∈ Ioo 0 (log 2) := by
    rw [← ka, ← xx]
    exact ⟨xi ⟨le_rfl, by norm_num⟩ ⟨hαm.1.le, hαm.2.le⟩ hαm.1,
      xi ⟨hαm.1.le, hαm.2.le⟩ ⟨by norm_num, le_rfl⟩ hαm.2⟩
  have hcont : ContinuousOn (fun y => halfEnvelopeSurface x y) (Icc 0 ym) := fun y hy =>
    (ke (x, y) ⟨⟨hx.1.le, hx.2.le⟩,
      ⟨hy.1, hy.2.trans hym.2.le⟩⟩).comp (continuousWithinAt_const.prodMk continuousWithinAt_id)
      fun _ hz => (⟨⟨hx.1.le, hx.2.le⟩, ⟨hz.1, hz.2.trans hym.2.le⟩⟩ :
        _ ∈ Icc 0 (log 2) ×ˢ Icc 0 (log 2))
  have hprod_lt : ∀ y ∈ Ioo 0 ym, halfCoordInv y * β < 1 / 2 := by
    intro y hy
    have hlt : halfCoordInv y < α_max := by
      rw [← xb ⟨hαm.1.le, hαm.2.le⟩]
      exact xp ⟨hy.1.le, le_trans hy.2.le hym.2.le⟩ ⟨hym.1.le, hym.2.le⟩ hy.2
    have hm := mul_lt_mul_of_pos_right hlt (show 0 < β by linarith [hβ.1])
    have heq : α_max * β = 1 / 2 := by
      dsimp only [α_max]; rw [one_div_mul_eq_div, div_eq_div_iff
        (mul_ne_zero two_ne_zero (by linarith [hβ.1])) two_ne_zero]; ring
    linarith
  refine str0 hcont
    (fun y hy => jf hx ⟨hy.1, lt_trans hy.2 hym.2⟩ (hprod_lt y hy)) ?_
  intro y₁ hy₁ y₂ hy₂ hlt
  have hsm : StrictMonoOn (fun v => -qv (halfCoordInv v) β) (Icc y₁ y₂) :=
    xh (a := y₁) (b := y₂)
      (fun v hv => (zew hx
        ⟨lt_of_lt_of_le hy₁.1 hv.1, lt_trans (lt_of_le_of_lt hv.2 hy₂.2) hym.2⟩
        (hprod_lt v ⟨lt_of_lt_of_le hy₁.1 hv.1,
          lt_of_le_of_lt hv.2 hy₂.2⟩)).continuousAt.continuousWithinAt)
      (fun v hv => zew hx
        ⟨lt_trans hy₁.1 hv.1, lt_trans (lt_trans hv.2 hy₂.2) hym.2⟩
        (hprod_lt v ⟨lt_trans hy₁.1 hv.1, lt_trans hv.2 hy₂.2⟩))
      (fun v hv => zbr
        (qx ⟨lt_trans hy₁.1 hv.1, lt_trans (lt_trans hv.2 hy₂.2) hym.2⟩)
        hβ (hprod_lt v ⟨lt_trans hy₁.1 hv.1, lt_trans hv.2 hy₂.2⟩))
  exact hsm ⟨le_rfl, hlt.le⟩ ⟨hlt.le, le_rfl⟩ hlt

private lemma zgu : halfCoordInv (log 2 / 2) < 7 / 10 := by
  have hlog2 : 0 < log 2 := log_pos (by norm_num)
  have hmem : log 2 / 2 ∈ Icc 0 (log 2) := ⟨by linarith, by linarith⟩
  have h7 : (7 / 10 : ℝ) ∈ Icc (1 / 2) 1 := by constructor <;> norm_num
  have hgt : log 2 / 2 < halfCoordMap (7 / 10) := by
    unfold halfCoordMap; rw [xu, show (7 / 10 : ℝ) - 1 / 2 = 1 / 5 by norm_num]
    unfold entropyTerm; have hl : 0 < log ((5 : ℝ) ^ 2 * (7 / 10) ^ 7) := log_pos (by norm_num)
    rw [log_mul (by norm_num) (by norm_num), log_pow, log_pow] at hl
    have hinv : log (1 / 5 : ℝ) = -log 5 := by rw [one_div, log_inv]
    rw [hinv]; push_cast at hl; linarith
  rw [← xb h7]; exact xp hmem (xt h7) hgt

private lemma hal4 :
    0 < halfEnvelopeSurface (log 2 / 2) (log 2 / 2) := by
  have hlog2 : 0 < log 2 := log_pos (by norm_num)
  have hmem : log 2 / 2 ∈ Icc 0 (log 2) := ⟨by linarith, by linarith⟩
  have hα := qs hmem; have hlt := zgu
  unfold halfEnvelopeSurface; rw [wz hα hα]; nlinarith [hα.1]

private lemma not3 : ¬ ConvexOn ℝ (Icc 0 (log 2) ×ˢ Icc 0 (log 2))
      (fun q : ℝ × ℝ => halfEnvelopeSurface q.1 q.2) := by
  intro hconv; have hlog2 : 0 < log 2 := log_pos (by norm_num)
  have hp1 : (log 2, (0 : ℝ)) ∈ Icc 0 (log 2) ×ˢ Icc 0 (log 2) :=
    ⟨⟨hlog2.le, le_rfl⟩, ⟨le_rfl, hlog2.le⟩⟩
  have hp2 : ((0 : ℝ), log 2) ∈ Icc 0 (log 2) ×ˢ Icc 0 (log 2) :=
    ⟨⟨le_rfl, hlog2.le⟩, ⟨hlog2.le, le_rfl⟩⟩
  have hmid := hconv.2 hp1 hp2 (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
  have hv1 : halfEnvelopeSurface (log 2) 0 = 0 := by
    unfold halfEnvelopeSurface
    rw [vn, vi,
      vv ⟨by norm_num, le_rfl⟩, xx, sub_self]
  have hv2 : halfEnvelopeSurface 0 (log 2) = 0 := by rw [vu, hv1]
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, hv1, hv2, mul_zero, add_zero,
    zero_add] at hmid
  rw [show (1 / 2 : ℝ) * log 2 = log 2 / 2 by ring] at hmid
  linarith [hal4]

private lemma zgh {α β : ℝ} (hβ : 1 / 2 < β) (hβα : β < α) (hα : α < 1)
    (hαβ : α * β < 1 / 2) : qy α β < qv α β := by
  let A := 2 * α - 1; let B := 2 * β - 1; let C := 3 - 2 * α - 2 * β
  have hB : 0 < B := by dsimp [B]; linarith
  have hBA : B < A := by dsimp [A, B]; linarith
  have hA : 0 < A := hB.trans hBA
  have hCAB : A * B < C := by
    have : C - A * B = 4 * (1 / 2 - α * β) := by dsimp [A, B, C]; ring
    linarith
  have hC : 0 < C := (mul_pos hA hB).trans hCAB
  have hrw : ∀ {u v}, u ∈ Ioo (1 / 2) 1 → v ∈ Ioo (1 / 2) 1 → u * v < 1 / 2 →
      qy u v = 1 - log (1 + (2 * u - 1) / (3 - 2 * u - 2 * v)) /
        log (1 + 1 / (2 * v - 1)) := fun {u v} hu hv huv => by
    have hs := xo hu.2.le hv.2.le huv; have h1v : 0 < 1 - v := sub_pos.mpr hv.2
    rw [jd hu hv huv, show 2 * v / (2 * v - 1) = 1 + 1 / (2 * v - 1) by
        rw [one_add_div (by linarith [hv.1]), sub_add_cancel],
      log_div hs.ne' h1v.ne', show log (3 / 2 - u - v) - log (1 - v) =
        -log ((1 - v) / (3 / 2 - u - v)) by rw [log_div h1v.ne' hs.ne']; ring,
      show (1 - v) / (3 / 2 - u - v) = 1 + (2 * u - 1) / (3 - 2 * u - 2 * v) by
        rw [one_add_div (by linarith), div_eq_div_iff hs.ne' (by linarith)]; ring, neg_div]; ring
  unfold qv
  rw [hrw ⟨hβ.trans hβα, hα⟩ ⟨hβ, hβα.trans hα⟩ hαβ,
    hrw ⟨hβ, hβα.trans hα⟩ ⟨hβ.trans hβα, hα⟩ (mul_comm α β ▸ hαβ),
    show 3 - 2 * β - 2 * α = C by dsimp [C]; ring]
  suffices hψ : log (1 + B / C) * log (1 + 1 / B) < log (1 + A / C) * log (1 + 1 / A) by
    linarith [(div_lt_div_iff₀ (log_pos (by linarith [one_div_pos.mpr hA]))
      (log_pos (by linarith [one_div_pos.mpr hB]))).mpr hψ]
  let g (t : ℝ) := (1 + 1 / t) * log (1 + t)
  have hdg : ∀ {t}, 0 < t → HasDerivAt g ((t - log (1 + t)) / t ^ 2) t := fun {t} ht => by
    simp_rw [g, one_div]
    refine (((hasDerivAt_inv ht.ne').const_add 1).mul
      ((hasDerivAt_log (show 1 + t ≠ 0 by linarith)).comp t
        ((hasDerivAt_id t).const_add 1))).congr_deriv ?_
    change -(t ^ 2)⁻¹ * _ + (1 + t⁻¹) * ((1 + t)⁻¹ * 1) = _
    have h1 := ht.ne'; have h2 : 1 + t ≠ 0 := by linarith
    dsimp only [Function.comp_def]; rw [eq_div_iff (pow_ne_zero 2 h1)]; field_simp; ring
  have hgm : StrictMonoOn g (Ioi 0) := fun t₁ ht₁ _ _ hlt => xh
    (fun t ht => (hdg (ht₁.trans_le ht.1)).continuousAt.continuousWithinAt)
    (fun t ht => hdg (ht₁.trans ht.1))
    (fun t ht => div_pos (by
      have hp : 0 < t := ht₁.trans ht.1
      linarith [log_lt_sub_one_of_pos (show 0 < 1 + t by linarith) (by linarith)])
      (sq_pos_of_pos (ht₁.trans ht.1))) ⟨le_rfl, hlt.le⟩ ⟨hlt.le, le_rfl⟩ hlt
  let ψ (w : ℝ) := log (1 + w / C) * log (1 + 1 / w)
  have hdψ : ∀ {w}, 0 < w → HasDerivAt ψ ((g (1 / w) - g (w / C)) / ((w + C) * (1 + w))) w :=
    fun {w} hw => by
      have d1 := (hasDerivAt_log (by positivity)).comp w
        (((hasDerivAt_id w).div_const C).const_add 1)
      have h1w : 0 < 1 + 1 / w := add_pos one_pos (one_div_pos.mpr hw)
      have d2 := (hasDerivAt_log (by simpa [one_div] using h1w.ne')).comp w
        ((hasDerivAt_inv hw.ne').const_add (1 : ℝ))
      refine ((d1.mul d2).congr_of_eventuallyEq (Eventually.of_forall fun z => by
        simp [ψ, one_div])).congr_deriv ?_; dsimp only [g]
      dsimp only [Function.comp_def, id_eq]
      have h1 := hw.ne'; have h2 := hC.ne'; have h3 : w + C ≠ 0 := by positivity
      have h4 : 1 + w ≠ 0 := by positivity
      have e1 : 1 + w / C = (w + C) / C := by field_simp; ring
      have e2 : 1 + w⁻¹ = (1 + w) / w := by field_simp; ring
      simp only [one_div, inv_inv, e1, e2]; field_simp; ring
  have hψm : ∀ {u v}, 0 < u → u < v → v ≤ sqrt C → ψ u < ψ v := fun {u v} hu huv hv =>
    xh
      (fun w hw => (hdψ (hu.trans_le hw.1)).continuousAt.continuousWithinAt)
      (fun w hw => hdψ (hu.trans hw.1))
      (fun w hw => by
        have hwp := hu.trans hw.1
        have hw2 : w * w < C := mul_self_sqrt hC.le ▸ mul_self_lt_mul_self hwp.le (hw.2.trans_le hv)
        exact div_pos (sub_pos.mpr (hgm (div_pos hwp hC) (one_div_pos.mpr hwp)
          ((div_lt_div_iff₀ hC hwp).mpr (by linarith)))) (by positivity))
      ⟨le_rfl, huv.le⟩ ⟨huv.le, le_rfl⟩ huv
  by_cases hle : A ≤ sqrt C
  · exact hψm hB hBA hle
  · have hsym : ψ (C / A) = ψ A := by
      dsimp only [ψ]; rw [div_div_cancel_left' hC.ne', one_div_div, one_div, mul_comm]
    change ψ B < ψ A; rw [← hsym]
    exact hψm hB ((lt_div_iff₀ hA).mpr (by linarith)) ((div_le_iff₀ hA).mpr
      (by have := mul_le_mul_of_nonneg_left (le_of_not_ge hle) (sqrt_nonneg C)
          rwa [mul_self_sqrt hC.le] at this))

/-- Exact coordinate geometry of `halfCoordMap`, its inverse `halfCoordInv`, and the lower-envelope
surface `halfEnvelopeSurface`: `halfCoordMap` is a continuous, strictly increasing, strictly concave
bijection `[1 / 2, 1] → [0, log 2]` with two-sided continuous inverse `halfCoordInv`; the surface
`halfEnvelopeSurface` is continuous, symmetric, and nonnegative on `[0, log 2]²`, vanishes
precisely when `1 / 2 ≤ halfCoordInv x * halfCoordInv y`, equals `log 2 - y` on `{0} × [0, log 2]`
and `log 2 - x` on `[0, log 2] × {0}`, is strictly convex in each coordinate separately on the
positive region `halfCoordInv x * halfCoordInv y < 1 / 2`, and is not jointly convex on
`[0, log 2]²`. -/
theorem halfCoordMap_and_surface_geometry :
    ContinuousOn halfCoordMap (Icc (1 / 2) 1) ∧
    StrictMonoOn halfCoordMap (Icc (1 / 2) 1) ∧
    StrictConcaveOn ℝ (Icc (1 / 2) 1) halfCoordMap ∧
    halfCoordMap (1 / 2) = 0 ∧
    halfCoordMap 1 = Real.log 2 ∧
    ContinuousOn halfCoordInv (Icc 0 (Real.log 2)) ∧
    (∀ t ∈ Icc (1 / 2) 1, halfCoordInv (halfCoordMap t) = t) ∧
    (∀ x ∈ Icc 0 (Real.log 2),
      halfCoordInv x ∈ Icc (1 / 2) 1 ∧ halfCoordMap (halfCoordInv x) = x) ∧
    ContinuousOn (fun q : ℝ × ℝ => halfEnvelopeSurface q.1 q.2)
      (Icc 0 (Real.log 2) ×ˢ Icc 0 (Real.log 2)) ∧
    (∀ x ∈ Icc 0 (Real.log 2), ∀ y ∈ Icc 0 (Real.log 2),
      halfEnvelopeSurface x y = halfEnvelopeSurface y x ∧
      0 ≤ halfEnvelopeSurface x y ∧
      (halfEnvelopeSurface x y = 0 ↔ 1 / 2 ≤ halfCoordInv x * halfCoordInv y)) ∧
    (∀ u ∈ Icc 0 (Real.log 2),
      halfEnvelopeSurface 0 u = Real.log 2 - u ∧
      halfEnvelopeSurface u 0 = Real.log 2 - u) ∧
    (∀ x ∈ Ioo 0 (Real.log 2),
      StrictConvexOn ℝ (Icc 0 (halfCoordMap (1 / (2 * halfCoordInv x))))
        (fun y => halfEnvelopeSurface x y) ∧
      StrictConvexOn ℝ (Icc 0 (halfCoordMap (1 / (2 * halfCoordInv x))))
        (fun y => halfEnvelopeSurface y x)) ∧
    ¬ ConvexOn ℝ (Icc 0 (Real.log 2) ×ˢ Icc 0 (Real.log 2))
      (fun q : ℝ × ℝ => halfEnvelopeSurface q.1 q.2) := by
  refine ⟨wu, xi, zhw,
    ka, xx, vs,
    fun _ ht => xb ht, fun _ hx => zgd hx,
    ke, ?_, ?_, ?_, not3⟩
  · intro x hx y hy
    refine ⟨vu x y,
      jg (qs hy) (qs hx), ?_⟩
    unfold halfEnvelopeSurface
    rw [xz (qs hy) (qs hx), mul_comm]
  · intro u hu
    have h1 : halfEnvelopeSurface u 0 = log 2 - u := by
      unfold halfEnvelopeSurface
      rw [vn, vv (qs hu),
        zm hu]
    exact ⟨(vu 0 u).trans h1, h1⟩
  · intro x hx
    have hsc := zfx hx
    refine ⟨hsc, ?_⟩
    simpa only [vu x] using hsc

end AnalyticGeometry

/-! ## Stolarsky contraction and strict domination of the P3 and P6 potentials -/

section ContractionAndPotentials

open Filter Real Set
open Finset hiding Icc Ico Ioc Ioo Ici Ioi mem_univ

private lemma wm {g z : ℝ} (hg : g ∈ Ioo 0 1) (hz : 0 < z) (hne : z ≠ 1) :
    z ^ g < (1 - g) + g * z := by
  set φ : ℝ → ℝ := fun w => (1 - g) + g * w - w ^ g
  have hdφ : ∀ w : ℝ, 0 < w → HasDerivAt φ (g * (1 - w ^ (g - 1))) w := by
    intro w hw
    have h1 : HasDerivAt (fun u => (1 - g) + g * u) g w :=
      (((hasDerivAt_id w).const_mul g).const_add (1 - g)).congr_deriv (by ring)
    have h2 : HasDerivAt (fun u : ℝ => u ^ g) (g * w ^ (g - 1)) w :=
      hasDerivAt_rpow_const (Or.inl (ne_of_gt hw))
    refine (h1.sub h2).congr_deriv ?_
    ring
  have hφpos : 0 < φ z := by
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hanti := str7
        (fun w hw => (hdφ w (lt_of_lt_of_le hz hw.1)).continuousAt.continuousWithinAt)
        (fun w hw => hdφ w (lt_trans hz hw.1))
        (fun w hw => by
          have hwp : 0 < w := lt_trans hz hw.1
          have hgt1 : 1 < w ^ (g - 1) := by
            have hinv : w ^ (g - 1) = (w⁻¹) ^ (1 - g) := by
              rw [inv_rpow hwp.le, ← rpow_neg hwp.le]; congr 1; ring
            rw [hinv]; exact one_lt_rpow ((one_lt_inv₀ hwp).mpr hw.2) (by linarith [hg.2])
          nlinarith [hg.1])
      have h := hanti ⟨le_rfl, hlt.le⟩ ⟨hlt.le, le_rfl⟩ hlt; simp only [φ, one_rpow] at h; linarith
    · have hmono := xh (a := 1) (b := z)
        (fun w hw => (hdφ w (by linarith [hw.1])).continuousAt.continuousWithinAt)
        (fun w hw => hdφ w (by linarith [hw.1]))
        (fun w hw => by
          have hlt1 : w ^ (g - 1) < 1 := rpow_lt_one_of_one_lt_of_neg hw.1 (by linarith [hg.2])
          nlinarith [hg.1])
      have h := hmono ⟨le_rfl, hgt.le⟩ ⟨hgt.le, le_rfl⟩ hgt; simp only [φ, one_rpow] at h; linarith
  simp only [φ] at hφpos; linarith

private lemma zhs {g u : ℝ} (hg : g ∈ Ioo 0 1) (hu : 0 < u) :
    (1 + u) ^ g < 1 + g * u := by
  have h := wm hg (show 0 < 1 + u by linarith) (by linarith); linarith

private lemma zhu {g v : ℝ} (hg : g ∈ Ioo 0 1) (hv : v ∈ Ioo 0 1) :
    g * v < 1 - (1 - v) ^ g := by
  have h := wm hg (show 0 < 1 - v by linarith [hv.2]) (by linarith [hv.1])
  linarith

private lemma zhp {g q₀ q₁ : ℝ} (hg : g ∈ Ioo 0 1)
    (hq₀ : q₀ ∈ Icc 0 1) (hq₁ : q₁ ∈ Icc 0 1) (hne : q₀ ≠ q₁) :
    q₀ ^ (1 - g) * q₁ ^ g + (1 - q₀) ^ (1 - g) * (1 - q₁) ^ g < 1 := by
  have hstrict : ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → a ≠ b → a ^ (1 - g) * b ^ g < (1 - g) * a + g * b := by
    intro a b ha hb hab; rcases eq_or_lt_of_le ha with rfl | hap
    · have hbp : 0 < b := lt_of_le_of_ne hb hab
      rw [zero_rpow (by linarith [hg.2]), zero_mul]; nlinarith [hg.1]
    · rcases eq_or_lt_of_le hb with rfl | hbp
      · rw [zero_rpow (ne_of_gt hg.1), mul_zero]
        nlinarith [hg.2]
      · have hne' : b / a ≠ 1 := fun h1 => hab ((div_eq_one_iff_eq (ne_of_gt hap)).mp h1).symm
        have h := mul_lt_mul_of_pos_left (wm hg (div_pos hbp hap) hne') hap
        have hlhs : a * (b / a) ^ g = a ^ (1 - g) * b ^ g := by
          rw [div_rpow hbp.le hap.le]
          calc a * (b ^ g / a ^ g) = (a ^ (1 : ℝ) / a ^ g) * b ^ g := by
                rw [rpow_one]; ring
            _ = a ^ (1 - g) * b ^ g := by rw [← rpow_sub hap]
        have hrhs : a * (1 - g + g * (b / a)) = (1 - g) * a + g * b := by
          have : a ≠ 0 := ne_of_gt hap; field_simp
        linarith
  have h1 := hstrict q₀ q₁ hq₀.1 hq₁.1 hne
  have h2 := hstrict (1 - q₀) (1 - q₁) (by linarith [hq₀.2]) (by linarith [hq₁.2])
    (fun he => hne (by linarith))
  linarith

private lemma zhl {g t : ℝ} (hg : g ∈ Ioo 0 1) (ht : t ∈ Ioo 0 1) :
    (1 - t ^ (1 + g)) / (1 - t ^ g) < (1 + g) / (2 * g) * (1 + t) := by
  let u := -log t / 2
  have hu : 0 < u := by dsimp [u]; linarith [log_neg ht.1 ht.2]
  have hte : t = exp (-2 * u) := by rw [show -2 * u = log t by dsimp [u]; ring, exp_log ht.1]
  have hde : ∀ r w : ℝ, HasDerivAt (fun z => exp (r * z)) (r * exp (r * w)) w := fun r w =>
    ((hasDerivAt_exp (r * w)).comp w ((hasDerivAt_id w).const_mul r)).congr_deriv (by simp; ring)
  have hdsh : ∀ r w : ℝ, HasDerivAt (fun z => sinh (r * z)) (r * cosh (r * w)) w := fun r w => by
    simp_rw [sinh_eq, cosh_eq, ← neg_mul]
    exact (((hde r w).sub (hde (-r) w)).div_const 2).congr_deriv (by ring)
  have hdch : ∀ r w : ℝ, HasDerivAt (fun z => cosh (r * z)) (r * sinh (r * w)) w := fun r w => by
    simp_rw [cosh_eq, sinh_eq, ← neg_mul]
    exact (((hde r w).add (hde (-r) w)).div_const 2).congr_deriv (by ring)
  have hsp : ∀ {z}, 0 < z → 0 < sinh z := fun {z} hz => by
    rw [sinh_eq]; linarith [exp_lt_exp.mpr (show -z < z by linarith)]
  have hdφ : ∀ w, HasDerivAt (fun w => sinh (g * w) * cosh (1 * w) - g * (cosh (g * w) * sinh (1 *
    w)))
      ((1 - g ^ 2) * sinh (g * w) * sinh w) w := fun w =>
    (((hdsh g w).mul (hdch 1 w)).sub (((hdch g w).mul (hdsh 1 w)).const_mul g)).congr_deriv
      (by simp only [one_mul]; ring)
  have hφ : 0 < sinh (g * u) * cosh u - g * (cosh (g * u) * sinh u) := by
    simpa using xh (a := 0) (b := u)
      (fun w _ => (hdφ w).continuousAt.continuousWithinAt) (fun w _ => hdφ w)
      (fun w hw => mul_pos (mul_pos (by nlinarith [hg.1,
        hg.2]) (hsp (mul_pos hg.1 hw.1))) (hsp hw.1))
      ⟨le_rfl, hu.le⟩ ⟨hu.le, le_rfl⟩ hu
  have hslt : g * sinh ((1 + g) * u) < (1 + g) * sinh (g * u) * cosh u := by
    rw [add_mul, one_mul, sinh_add]; linarith
  have htr : ∀ r : ℝ, 1 - t ^ r = 2 * exp (-r * u) * sinh (r * u) := fun r => by
    rw [hte, ← exp_mul, sinh_eq, show 2 * exp (-r * u) * ((exp (r * u) - exp (-(r * u))) / 2) =
      exp (-r * u) * exp (r * u) - exp (-r * u) * exp (-(r * u)) by ring, ← exp_add, ← exp_add,
      show -r * u + r * u = 0 by ring, exp_zero, show -r * u + -(r * u) = -2 * u * r by ring]
  have h1t : 1 + t = 2 * exp (-u) * cosh u := by
    rw [hte, cosh_eq, show 2 * exp (-u) * ((exp u + exp (-u)) / 2) =
      exp (-u) * exp u + exp (-u) * exp (-u) by ring, ← exp_add, ← exp_add, neg_add_cancel,
      exp_zero, show -u + -u = -2 * u by ring]
  rw [div_lt_iff₀ (sub_pos.mpr (rpow_lt_one ht.1.le ht.2 hg.1)), htr (1 + g), htr g, h1t,
    show -(1 + g) * u = -u + -g * u by ring, exp_add]
  have hm := mul_lt_mul_of_pos_left ((lt_div_iff₀' hg.1).mpr hslt)
    (show 0 < 2 * exp (-u) * exp (-g * u) by positivity)
  have := hg.1.ne'; field_simp at hm ⊢; linarith

private lemma zhr {g p₂ p₃ : ℝ} (hg : g ∈ Ioo 0 1)
    (hp₂ : 0 < p₂) (h23 : p₂ < p₃) (hp₃ : p₃ < 1) :
    (p₃ ^ (1 + g) - p₂ ^ (1 + g)) / (p₃ ^ g - p₂ ^ g) +
      ((1 - p₂) ^ (1 + g) - (1 - p₃) ^ (1 + g)) / ((1 - p₂) ^ g - (1 - p₃) ^ g) < (1 + g) / g := by
  have hs : ∀ {a b}, 0 < a → a < b →
      (b ^ (1 + g) - a ^ (1 + g)) / (b ^ g - a ^ g) < (1 + g) / (2 * g) * (a + b) :=
        fun {a b} ha h => by
    have hb := ha.trans h; have he := (mul_div_cancel₀ a hb.ne').symm
    have hm := mul_lt_mul_of_pos_left
      (zhl hg ⟨div_pos ha hb, (div_lt_one hb).mpr h⟩) hb
    have hq : (b ^ (1 + g) - a ^ (1 + g)) / (b ^ g - a ^ g) =
        b * ((1 - (a / b) ^ (1 + g)) / (1 - (a / b) ^ g)) := by
      have e1 : b ^ (1 + g) - a ^ (1 + g) = b ^ g * (b * (1 - (a / b) ^ (1 + g))) := by
        conv_lhs => rw [he, mul_rpow hb.le (div_pos ha hb).le]
        rw [rpow_add hb, rpow_one]; ring
      have e2 : b ^ g - a ^ g = b ^ g * (1 - (a / b) ^ g) := by
        conv_lhs => rw [he, mul_rpow hb.le (div_pos ha hb).le]
        ring
      rw [e1, e2, mul_div_mul_left _ _ (rpow_pos_of_pos hb g).ne', mul_div_assoc]
    have er : b * ((1 + g) / (2 * g) * (1 + a / b)) = (1 + g) / (2 * g) * (a + b) := by
      conv_rhs => rw [he]
      ring
    linarith
  have h1 := add_lt_add (hs hp₂ h23) (hs (sub_pos.mpr hp₃) (sub_lt_sub_left h23 1))
  have := hg.1.ne'; exact h1.trans_eq (by field_simp; ring)

private noncomputable def qq (u : ℝ) : ℝ := (1 + exp (-u))⁻¹
private noncomputable def ql (p : ℝ) : ℝ := log (p / (1 - p))

private lemma zw (u : ℝ) : qq u ∈ Ioo 0 1 :=
  ⟨inv_pos.mpr (by linarith [exp_pos (-u)]), inv_lt_one_of_one_lt₀ (by linarith [exp_pos (-u)])⟩

private lemma wl (u : ℝ) : 1 - qq u = qq (-u) := by
  unfold qq; rw [neg_neg, eq_comm]; field_simp
  linarith [show exp (-u) * exp u = 1 by rw [← exp_add, neg_add_cancel, exp_zero]]

private lemma wo (u : ℝ) :
    HasDerivAt qq (qq u * (1 - qq u)) u := by
  have hp : 1 + exp (-u) ≠ 0 := by positivity
  unfold qq; exact ((((hasDerivAt_exp (-u)).comp u (hasDerivAt_id u).neg).const_add 1).inv
    hp).congr_deriv (by dsimp only [Function.comp_def]; field_simp; ring)

private lemma vj : StrictMono qq := fun _ _ h =>
  xh (fun w _ => (wo w).continuousAt.continuousWithinAt)
    (fun w _ => wo w)
    (fun w _ => mul_pos (zw w).1 (sub_pos.mpr (zw w).2))
    ⟨le_rfl, h.le⟩ ⟨h.le, le_rfl⟩ h

private lemma zj {p : ℝ} (hp : p ∈ Ioo 0 1) : qq (ql p) = p := by
  unfold qq ql; rw [← log_inv, inv_div, exp_log (div_pos (sub_pos.mpr hp.2) hp.1)]
  have := hp.1.ne'; field_simp; ring

private lemma zfv : StrictMonoOn ql (Ioo 0 1) := fun _ hp _ hq h =>
  by_contra fun hg => h.not_ge (by
    simpa [zj hp, zj hq] using
      vj.monotone (le_of_not_gt hg))

private noncomputable def zz (g u : ℝ) : ℝ :=
  log (qq u ^ g / (1 - (1 - qq u) ^ g))
private noncomputable def vr (g u : ℝ) : ℝ :=
  log ((1 - qq u ^ g) / (1 - qq u) ^ g)
private noncomputable def xm (g u₂ u₃ : ℝ) : ℝ :=
  log ((qq u₃ ^ g - qq u₂ ^ g) / ((1 - qq u₂) ^ g - (1 - qq u₃) ^ g))

private lemma zcc (g u : ℝ) (_ : 0 < g) : vr g u = -zz g (-u) := by
  unfold vr zz; rw [← wl, sub_sub_cancel, ← log_inv, inv_div]

private lemma kj {g : ℝ} (hg : g ∈ Ioo 0 1) (u u' : ℝ) :
    ∃ a ∈ Ioo 0 (1 - g), zz g u' - zz g u = -a * (u' - u) := by
  let dF (w : ℝ) := -(g * ((1 - qq w) ^ g - (1 - qq w)) / (1 - (1 - qq w) ^ g))
  have hd : ∀ w, HasDerivAt (zz g) (dF w) w := fun w => by
    have hp := zw w; have hq := sub_pos.mpr hp.2
    have hpg := rpow_pos_of_pos hp.1 g
    have h1q : 0 < 1 - (1 - qq w) ^ g :=
      sub_pos.mpr (rpow_lt_one hq.le (by linarith [hp.1]) hg.1)
    have hdp := wo w
    refine ((((hasDerivAt_log hpg.ne').comp w
        ((hasDerivAt_rpow_const (Or.inl hp.1.ne')).comp w hdp)).sub
      ((hasDerivAt_log h1q.ne').comp w
        (((hasDerivAt_rpow_const (Or.inl hq.ne')).comp w (hdp.const_sub 1)).const_sub
          1))).congr_of_eventuallyEq (Eventually.of_forall fun z =>
        log_div (rpow_pos_of_pos (zw z).1 g).ne' (sub_pos.mpr (rpow_lt_one
          (sub_pos.mpr (zw z).2).le (by linarith [(zw z).1]) hg.1)).ne')
      ).congr_deriv ?_
    change (qq w ^ g)⁻¹ * _ - _ * -(_ * -_) = _; dsimp only [dF]
    have hpw : ∀ x : ℝ, 0 < x → x ^ (g - 1) * x = x ^ g := fun x hx => by
      rw [rpow_sub_one hx.ne', div_mul_cancel₀ _ hx.ne']
    have := hpw _ hp.1; have := hpw _ hq; have := hpg.ne'; have :=
      h1q.ne'; field_simp; linear_combination
      g * (1 - qq w) * (1 - (1 - qq w) ^ g) * hpw _ hp.1 -
      g * qq w ^ g * qq w * hpw _ hq
  have hbd : ∀ w, -dF w ∈ Ioo 0 (1 - g) := fun w => by
    simp only [dF, neg_neg]
    have hq : 1 - qq w ∈ Ioo 0 1 :=
      ⟨sub_pos.mpr (zw w).2, by linarith [(zw w).1]⟩
    have hden := sub_pos.mpr (rpow_lt_one hq.1.le hq.2 hg.1)
    have hlt := rpow_lt_rpow_of_exponent_gt hq.1 hq.2 hg.2; rw [rpow_one] at hlt
    exact ⟨div_pos (mul_pos hg.1 (sub_pos.mpr hlt)) hden,
      (div_lt_iff₀ hden).mpr (by linarith [wm hg hq.1 hq.2.ne])⟩
  have hm : ∀ {a b}, a < b → ∃ c, zz g b - zz g a = dF c * (b - a) := fun h => by
    obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope _ dF h
      (fun w _ => (hd w).continuousAt.continuousWithinAt) fun w _ => hd w
    exact ⟨c, ((eq_div_iff (sub_pos.mpr h).ne').mp hc).symm⟩
  rcases lt_trichotomy u u' with h | rfl | h
  · obtain ⟨c, hc⟩ := hm h; exact ⟨-dF c, hbd c, by linarith⟩
  · exact ⟨(1 - g) / 2, ⟨by linarith [hg.2], by linarith [hg.2]⟩, by ring⟩
  · obtain ⟨c, hc⟩ := hm h; exact ⟨-dF c, hbd c, by linarith⟩

private lemma zcy {g : ℝ} (hg : g ∈ Ioo 0 1) (u u' : ℝ) :
    ∃ a ∈ Ioo 0 (1 - g), vr g u' - vr g u = -a * (u' - u) := by
  obtain ⟨a, ha, heq⟩ := kj hg (-u) (-u')
  refine ⟨a, ha, ?_⟩
  rw [zcc g u' hg.1, zcc g u hg.1]; linarith

private noncomputable def xv (g u₂ u₃ : ℝ) : ℝ :=
  g * (qq u₂ ^ g * (1 - qq u₂) / (qq u₃ ^ g - qq u₂ ^ g) -
    qq u₂ * (1 - qq u₂) ^ g / ((1 - qq u₂) ^ g - (1 - qq u₃) ^ g))

private lemma zhe {g u₂ u₃ : ℝ} (hg : g ∈ Ioo 0 1) (h23 : u₂ < u₃) :
    0 < xv g u₂ u₃ := by
  set p₂ := qq u₂; set p₃ := qq u₃; have hp₂ : p₂ ∈ Ioo 0 1 := zw u₂
  have hp₃ : p₃ ∈ Ioo 0 1 := zw u₃; have hlt : p₂ < p₃ := vj h23
  have hd1 : 0 < p₃ ^ g - p₂ ^ g := sub_pos.mpr (rpow_lt_rpow hp₂.1.le hlt hg.1)
  have hd2 : 0 < (1 - p₂) ^ g - (1 - p₃) ^ g :=
    sub_pos.mpr (rpow_lt_rpow (by linarith [hp₃.2]) (by linarith) hg.1)
  set δ := p₃ - p₂; have hδ : 0 < δ := sub_pos.mpr hlt
  have hub : p₃ ^ g - p₂ ^ g < p₂ ^ g * (g * (δ / p₂)) := by
    have heq : p₃ = p₂ * (1 + δ / p₂) := by
      simp only [δ]; have : p₂ ≠ 0 := ne_of_gt hp₂.1; field_simp; ring
    have hrp : p₃ ^ g = p₂ ^ g * (1 + δ / p₂) ^ g := by
      rw [heq, mul_rpow hp₂.1.le (add_nonneg zero_le_one (div_pos hδ hp₂.1).le)]
    linarith [mul_lt_mul_of_pos_left (zhs hg (div_pos hδ hp₂.1))
      (rpow_pos_of_pos hp₂.1 g)]
  have hlb : (1 - p₂) ^ g * (g * (δ / (1 - p₂))) < (1 - p₂) ^ g - (1 - p₃) ^ g := by
    have hq₂ : 0 < 1 - p₂ := sub_pos.mpr hp₂.2
    have hv : δ / (1 - p₂) ∈ Ioo 0 1 :=
      ⟨div_pos hδ hq₂, (div_lt_one hq₂).mpr (by simp only [δ]; linarith [hp₃.2])⟩
    have heq : 1 - p₃ = (1 - p₂) * (1 - δ / (1 - p₂)) := by
      simp only [δ]; have : 1 - p₂ ≠ 0 := ne_of_gt hq₂; field_simp; ring
    have hrp : (1 - p₃) ^ g = (1 - p₂) ^ g * (1 - δ / (1 - p₂)) ^ g := by
      rw [heq, mul_rpow hq₂.le (by linarith [hv.2])]
    linarith [mul_lt_mul_of_pos_left (zhu hg hv) (rpow_pos_of_pos hq₂ g)]
  have hc1 : p₂ * (1 - p₂) / (g * δ) < p₂ ^ g * (1 - p₂) / (p₃ ^ g - p₂ ^ g) := by
    rw [div_lt_div_iff₀ (mul_pos hg.1 hδ) hd1]
    have h := mul_lt_mul_of_pos_left hub (mul_pos hp₂.1 (sub_pos.mpr hp₂.2))
    have hr : p₂ * (1 - p₂) * (p₂ ^ g * (g * (δ / p₂))) = p₂ ^ g * (1 - p₂) * (g * δ) := by
      have : p₂ ≠ 0 := ne_of_gt hp₂.1; field_simp
    linarith
  have hc2 : p₂ * (1 - p₂) ^ g / ((1 - p₂) ^ g - (1 - p₃) ^ g) < p₂ * (1 - p₂) / (g * δ) := by
    rw [div_lt_div_iff₀ hd2 (mul_pos hg.1 hδ)]
    have h := mul_lt_mul_of_pos_left hlb (mul_pos hp₂.1 (sub_pos.mpr hp₂.2))
    have hr : p₂ * (1 - p₂) * ((1 - p₂) ^ g * (g * (δ / (1 - p₂)))) =
        p₂ * (1 - p₂) ^ g * (g * δ) := by
      have : 1 - p₂ ≠ 0 := ne_of_gt (sub_pos.mpr hp₂.2); field_simp
    linarith
  unfold xv; exact mul_pos hg.1 (by linarith)

private lemma zia {g u₂ u₃ : ℝ} (hg : g ∈ Ioo 0 1) (h23 : u₂ < u₃) :
    xv g u₂ u₃ + xv g (-u₃) (-u₂) < 1 - g := by
  set p₂ := qq u₂; set p₃ := qq u₃; have hp₂ : p₂ ∈ Ioo 0 1 := zw u₂
  have hp₃ : p₃ ∈ Ioo 0 1 := zw u₃; have hlt : p₂ < p₃ := vj h23
  have hd1 : p₃ ^ g - p₂ ^ g ≠ 0 := ne_of_gt (sub_pos.mpr (rpow_lt_rpow hp₂.1.le hlt hg.1))
  have hd2 : (1 - p₂) ^ g - (1 - p₃) ^ g ≠ 0 :=
    ne_of_gt (sub_pos.mpr (rpow_lt_rpow (by linarith [hp₃.2]) (by linarith) hg.1))
  have hl1 : qq (-u₃) = 1 - p₃ := (wl u₃).symm
  have hl2 : qq (-u₂) = 1 - p₂ := (wl u₂).symm
  have hr1 : 1 - qq (-u₃) = p₃ := by rw [hl1]; ring
  have hr2 : 1 - qq (-u₂) = p₂ := by rw [hl2]; ring
  have hpow : ∀ x : ℝ, 0 < x → x ^ g * x = x ^ (1 + g) := fun x hx => by
    rw [show 1 + g = g + 1 by ring, rpow_add hx, rpow_one]
  have hid : xv g u₂ u₃ + xv g (-u₃) (-u₂) =
      g * ((p₃ ^ (1 + g) - p₂ ^ (1 + g)) / (p₃ ^ g - p₂ ^ g) +
        ((1 - p₂) ^ (1 + g) - (1 - p₃) ^ (1 + g)) / ((1 - p₂) ^ g - (1 - p₃) ^ g) - 2) := by
    unfold xv; rw [hr1, hr2, hl1, hl2]
    simp only [p₂, p₃] at *
    have e1 : p₂ ^ g * (1 - p₂) - p₃ ^ g * (1 - p₃) =
        (p₃ ^ (1 + g) - p₂ ^ (1 + g)) - (p₃ ^ g - p₂ ^ g) := by
      rw [← hpow p₂ hp₂.1, ← hpow p₃ hp₃.1]; ring
    have e2 : (1 - p₃) ^ g * (1 - (1 - p₃)) - (1 - p₂) ^ g * (1 - (1 - p₂)) =
        (1 - p₂) ^ (1 + g) - (1 - p₃) ^ (1 + g) - ((1 - p₂) ^ g - (1 - p₃) ^ g) := by
      rw [← hpow (1 - p₂) (sub_pos.mpr hp₂.2), ← hpow (1 - p₃) (sub_pos.mpr hp₃.2)]; ring
    have f1 : (p₂ ^ g * (1 - p₂) - p₃ ^ g * (1 - p₃)) / (p₃ ^ g - p₂ ^ g) =
        (p₃ ^ (1 + g) - p₂ ^ (1 + g)) / (p₃ ^ g - p₂ ^ g) - 1 := by
      rw [e1, sub_div, div_self hd1]
    have f2 : (p₃ * (1 - p₃) ^ g - p₂ * (1 - p₂) ^ g) / ((1 - p₂) ^ g - (1 - p₃) ^ g) =
        ((1 - p₂) ^ (1 + g) - (1 - p₃) ^ (1 + g)) / ((1 - p₂) ^ g - (1 - p₃) ^ g) - 1 := by
      rw [show p₃ * (1 - p₃) ^ g - p₂ * (1 - p₂) ^ g =
        (1 - p₃) ^ g * (1 - (1 - p₃)) - (1 - p₂) ^ g * (1 - (1 - p₂)) by ring,
        e2, sub_div, div_self hd2]
    rw [← mul_add, show p₂ ^ g * (1 - p₂) / (p₃ ^ g - p₂ ^ g) -
        p₂ * (1 - p₂) ^ g / ((1 - p₂) ^ g - (1 - p₃) ^ g) +
        ((1 - p₃) ^ g * p₃ / ((1 - p₂) ^ g - (1 - p₃) ^ g) -
          (1 - p₃) * p₃ ^ g / (p₃ ^ g - p₂ ^ g)) =
        (p₂ ^ g * (1 - p₂) - p₃ ^ g * (1 - p₃)) / (p₃ ^ g - p₂ ^ g) +
        (p₃ * (1 - p₃) ^ g - p₂ * (1 - p₂) ^ g) / ((1 - p₂) ^ g - (1 - p₃) ^ g) by ring,
      f1, f2]; ring
  rw [hid]
  have hst := mul_lt_mul_of_pos_left
    (sub_lt_sub_right (zhr hg hp₂.1 hlt hp₃.2) 2) hg.1
  have hrhs : g * ((1 + g) / g - 2) = 1 - g := by have : g ≠ 0 := ne_of_gt hg.1; field_simp; ring
  linarith

private lemma wb {g : ℝ} (hg : g ∈ Ioo 0 1) {u₂ u₃ u₂' u₃' : ℝ}
    (h : u₂ < u₃) (h' : u₂' < u₃') :
    ∃ a₁ a₂ : ℝ, 0 < a₁ ∧ 0 < a₂ ∧ a₁ + a₂ < 1 - g ∧
      xm g u₂' u₃' - xm g u₂ u₃ = -a₁ * (u₂' - u₂) - a₂ * (u₃' - u₃) := by
  let U₂ (τ : ℝ) := (1 - τ) * u₂ + τ * u₂'; let U₃ (τ : ℝ) := (1 - τ) * u₃ + τ * u₃'
  have hlt : ∀ τ ∈ Icc (0 : ℝ) 1, U₂ τ < U₃ τ := fun τ hτ =>
    (eq_or_lt_of_le hτ.1).elim (fun h0 => by simpa [U₂, U₃, ← h0] using h) fun h0 => by
      dsimp [U₂, U₃]; nlinarith [mul_nonneg (sub_nonneg.mpr hτ.2) (sub_pos.mpr h).le]
  have hd : ∀ τ ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => xm g (U₂ s) (U₃ s))
      (-xv g (U₂ τ) (U₃ τ) * (u₂' - u₂) -
        xv g (-U₃ τ) (-U₂ τ) * (u₃' - u₃)) τ := fun τ hτ => by
    have hU := hlt τ hτ
    have hdL : ∀ a b : ℝ, HasDerivAt (fun s => (1 - s) * a + s * b) (b - a) τ := fun a b =>
      ((((hasDerivAt_id τ).const_sub 1).mul_const a).add
        ((hasDerivAt_id τ).mul_const b)).congr_deriv (by ring)
    have hlg : ∀ (U : ℝ → ℝ) (dU : ℝ), HasDerivAt U dU τ → HasDerivAt (fun s => qq (U s) ^ g)
          (g * qq (U τ) ^ g * (1 - qq (U τ)) * dU) τ ∧
        HasDerivAt (fun s => (1 - qq (U s)) ^ g)
          (-(g * qq (U τ) * (1 - qq (U τ)) ^ g * dU)) τ := fun U dU hdU => by
      have hp := zw (U τ); have hq := sub_pos.mpr hp.2
      have hdu := (wo (U τ)).comp τ hdU
      have hpw : ∀ x : ℝ, 0 < x → x ^ (g - 1) * x = x ^ g := fun x hx => by
        rw [rpow_sub_one hx.ne', div_mul_cancel₀ _ hx.ne']
      exact ⟨(hdu.rpow_const (p := g) (Or.inl hp.1.ne')).congr_deriv
          (by dsimp only [Function.comp_def]
              linear_combination g * (1 - qq (U τ)) * dU * hpw _ hp.1),
        (((hasDerivAt_const τ (1 : ℝ)).sub hdu).rpow_const (p := g) (Or.inl hq.ne')).congr_deriv
          (by dsimp only [Function.comp_def, Pi.sub_apply]; simp only [zero_sub]
              linear_combination -(g * qq (U τ) * dU) * hpw _ hq)⟩
    rcases hlg U₂ _ (hdL u₂ u₂') with ⟨p₂d, q₂d⟩; rcases hlg U₃ _ (hdL u₃ u₃') with ⟨p₃d, q₃d⟩
    have hN : 0 < qq (U₃ τ) ^ g - qq (U₂ τ) ^ g :=
      sub_pos.mpr (rpow_lt_rpow (zw _).1.le (vj hU) hg.1)
    have hD : 0 < (1 - qq (U₂ τ)) ^ g - (1 - qq (U₃ τ)) ^ g := sub_pos.mpr
      (rpow_lt_rpow (sub_pos.mpr (zw _).2).le
        (sub_lt_sub_left (vj hU) 1) hg.1)
    refine ((((hasDerivAt_log hN.ne').comp τ (p₃d.sub p₂d)).sub
      ((hasDerivAt_log hD.ne').comp τ (q₂d.sub q₃d))).congr_of_eventuallyEq (by
        filter_upwards [((hdL u₂ u₂').continuousAt.sub (hdL u₃ u₃').continuousAt).eventually
          (Iio_mem_nhds (sub_neg.mpr hU))] with s hs
        have hsp := vj (sub_neg.mp hs)
        exact log_div (sub_pos.mpr (rpow_lt_rpow (zw _).1.le hsp hg.1)).ne'
          (sub_pos.mpr (rpow_lt_rpow (sub_pos.mpr (zw _).2).le
            (by linarith) hg.1)).ne')).congr_deriv ?_
    unfold xv
    simp only [← wl (U₂ τ), ← wl (U₃ τ), sub_sub_cancel]
    have := hN.ne'; have := hD.ne'; field_simp; ring
  obtain ⟨τ, hτ, hsl⟩ := exists_hasDerivAt_eq_slope (fun s => xm g (U₂ s) (U₃ s)) _
    zero_lt_one (fun s hs => (hd s hs).continuousAt.continuousWithinAt)
    (fun s hs => hd s ⟨hs.1.le, hs.2.le⟩)
  have hUτ := hlt τ ⟨hτ.1.le, hτ.2.le⟩
  exact ⟨_, _, zhe hg hUτ, zhe hg (neg_lt_neg hUτ),
    zia hg hUτ, by simpa [U₂, U₃] using hsl.symm⟩

private noncomputable def qz (g d x y : ℝ) : ℝ :=
  (x ^ d + (1 - x ^ d) * y ^ g) * (1 - x) ^ d * (1 - y) ^ g

private noncomputable def qw (g d s₁ s₂ t₁ : ℝ) : ℝ := s₂ ^ d + (s₁ ^ d - s₂ ^ d) * t₁ ^ g

private noncomputable def qu (g d s₁ s₂ t₁ : ℝ) : ℝ :=
  (1 - s₁) ^ d + ((1 - s₂) ^ d - (1 - s₁) ^ d) * (1 - t₁) ^ g

private noncomputable def qr (g d s₁ s₂ t₁ : ℝ) : ℝ :=
  qw g d s₁ s₂ t₁ * qu g d s₁ s₂ t₁

private noncomputable def ze (g d s₁ s₂ t₁ t₂ : ℝ) : ℝ :=
  s₂ ^ d + (s₁ ^ d - s₂ ^ d) * t₁ ^ g + (1 - s₁ ^ d) * t₂ ^ g

private noncomputable def zf (g d s₁ s₂ t₁ t₂ : ℝ) : ℝ :=
  (1 - s₁) ^ d * (1 - t₂) ^ g + ((1 - s₂) ^ d - (1 - s₁) ^ d) * (1 - t₁) ^ g

private noncomputable def zh (g d s₁ s₂ t₁ t₂ : ℝ) : ℝ :=
  ze g d s₁ s₂ t₁ t₂ * zf g d s₁ s₂ t₁ t₂

private lemma zfb (g d x y : ℝ) : qz g d x y = qz d g y x := by
  unfold qz; ring

private lemma zhv {d : ℝ} (g x y : ℝ) (hd : 0 < d) :
    qr g d 1 x y = qz g d x y := by
  unfold qr qw qu qz; rw [one_rpow, sub_self, zero_rpow (ne_of_gt hd)]; ring

private lemma wp (g d s₁ s₂ t₁ t₂ : ℝ) : zh g d s₁ s₂ t₁ t₂ = zh d g t₁ t₂ s₁ s₂ := by
  unfold zh ze zf; ring

private lemma qby {r A B G' : ℝ} {G : ℝ → ℝ} (hr : r ∈ Ioo 0 1)
    (hA : 0 < A) (hB : 0 < B) (hG0 : 0 < G 0) (hG : HasDerivAt G G' 0) :
    ∃ ε ∈ Ioo (0 : ℝ) 1, A * G 0 < (A + B * ε ^ r) * G ε := by
  set M := |G'| + 1; have hM : 0 < M := by positivity
  obtain ⟨δ₁, hδ₁, Hsl⟩ := Metric.tendsto_nhdsWithin_nhds.mp
    (hasDerivAt_iff_tendsto_slope.mp hG) 1 one_pos
  have hbase : 0 < B * G 0 / ((A + B) * M) := by positivity
  have h1r : 0 < 1 - r := sub_pos.mpr hr.2
  set η : ℝ := min (1 / 2) (min (δ₁ / 2) ((B * G 0 / ((A + B) * M)) ^ (1 / (1 - r)) / 2))
  have hη : 0 < η :=
    lt_min (by norm_num) (lt_min (half_pos hδ₁) (half_pos (rpow_pos_of_pos hbase _)))
  have hη1 : η < 1 := lt_of_le_of_lt (min_le_left _ _) (by norm_num)
  refine ⟨η, ⟨hη, hη1⟩, ?_⟩
  have hη_δ : dist η 0 < δ₁ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hη]
    have h1 : η ≤ δ₁ / 2 := (min_le_right _ _).trans (min_le_left _ _); linarith
  have hsl := Hsl (mem_compl_singleton_iff.mpr (ne_of_gt hη)) hη_δ
  simp only [slope_def_field, sub_zero, Real.dist_eq] at hsl
  have hG_lb : G 0 - M * η ≤ G η := by
    have h1 : -M < (G η - G 0) / η := by
      rw [abs_lt] at hsl; have := neg_abs_le G'; simp only [M]; linarith
    rw [lt_div_iff₀ hη] at h1; linarith
  have hη_pow : η ^ (1 - r) < B * G 0 / ((A + B) * M) := by
    have hlt : η < (B * G 0 / ((A + B) * M)) ^ (1 / (1 - r)) :=
      lt_of_le_of_lt (le_trans (min_le_right _ _) (min_le_right _ _))
        (half_lt_self (rpow_pos_of_pos hbase _))
    have h := rpow_lt_rpow hη.le hlt h1r
    rwa [← rpow_mul hbase.le, one_div_mul_cancel (ne_of_gt h1r), rpow_one] at h
  have hηr_lt : η ^ r < 1 := rpow_lt_one hη.le hη1 hr.1
  have hmul := mul_lt_mul_of_pos_left hη_pow
    (mul_pos (rpow_pos_of_pos hη r) (by positivity : 0 < (A + B) * M))
  have hl : η ^ r * ((A + B) * M) * η ^ (1 - r) = (A + B) * M * η := by
    calc η ^ r * ((A + B) * M) * η ^ (1 - r) = (A + B) * M * (η ^ r * η ^ (1 - r)) := by ring
      _ = (A + B) * M * η := by rw [← rpow_add hη, show r + (1 - r) = 1 by ring, rpow_one]
  have hr' : η ^ r * ((A + B) * M) * (B * G 0 / ((A + B) * M)) = B * G 0 * η ^ r := by
    have : (A + B) * M ≠ 0 := by positivity
    field_simp
  rw [hl, hr'] at hmul
  have hstep : (A + B * η ^ r) * (G 0 - M * η) ≤ (A + B * η ^ r) * G η :=
    mul_le_mul_of_nonneg_left hG_lb (by positivity)
  have hle_ab : (A + B * η ^ r) * (M * η) ≤ (A + B) * M * η := by
    have : η ^ r < 1 := rpow_lt_one hη.le hη1 hr.1
    have : B * η ^ r ≤ B := by linarith [mul_lt_mul_of_pos_left this hB]
    have := mul_le_mul_of_nonneg_right (add_le_add_right this A) (mul_pos hM hη).le; linarith
  linarith [show (A + B * η ^ r) * (G 0 - M * η) =
    A * G 0 + B * G 0 * η ^ r - (A + B * η ^ r) * (M * η) by ring]

private def vc (g d s₁ s₂ t₁ : ℝ) : Prop := 0 < s₂ ∧ s₂ < s₁ ∧ s₁ < 1 ∧ t₁ ∈ Ioo 0 1 ∧
  (1 - d) * ql (1 - s₁) =
    log (qw g d s₁ s₂ t₁ / qu g d s₁ s₂ t₁) + vr g (ql (1 - t₁)) ∧
  (1 - d) * ql (1 - s₂) =
    log (qw g d s₁ s₂ t₁ / qu g d s₁ s₂ t₁) + zz g (ql (1 - t₁)) ∧
  (1 - g) * ql (1 - t₁) = log (qw g d s₁ s₂ t₁ / qu g d s₁ s₂ t₁) +
      xm d (ql (1 - s₁)) (ql (1 - s₂))

private lemma zas {g d s₁ s₂ t₁ : ℝ} (hd : 0 < d)
    (hs₂ : 0 < s₂) (h21 : s₂ ≤ s₁) (ht₁ : 0 ≤ t₁) :
    0 < qw g d s₁ s₂ t₁ := by
  unfold qw; have h1 : 0 < s₂ ^ d := rpow_pos_of_pos hs₂ d
  have h2 : 0 ≤ (s₁ ^ d - s₂ ^ d) * t₁ ^ g :=
    mul_nonneg (sub_nonneg.mpr (rpow_le_rpow hs₂.le h21 hd.le)) (rpow_nonneg ht₁ g)
  linarith

private lemma wr {g d s₁ s₂ t₁ : ℝ} (hd : 0 < d)
    (h21 : s₂ ≤ s₁) (hs₁ : s₁ < 1) (ht₁ : t₁ ≤ 1) :
    0 < qu g d s₁ s₂ t₁ := by
  unfold qu; have h1 : 0 < (1 - s₁) ^ d := rpow_pos_of_pos (sub_pos.mpr hs₁) d
  have h2 : 0 ≤ ((1 - s₂) ^ d - (1 - s₁) ^ d) * (1 - t₁) ^ g :=
    mul_nonneg (sub_nonneg.mpr (rpow_le_rpow (by linarith) (by linarith) hd.le))
      (rpow_nonneg (by linarith) g)
  linarith

private lemma zgm {g d s₁ s₂ t₁ s₁' s₂' t₁' : ℝ} (hg : g ∈ Ioo 0 1) (hd : d ∈ Ioo 0 1)
    (h : vc g d s₁ s₂ t₁) (h' : vc g d s₁' s₂' t₁') :
    s₁ = s₁' ∧ s₂ = s₂' ∧ t₁ = t₁' := by
  have hstep : ∀ {a₁ a₂ b₁ a₁' a₂' b₁' : ℝ},
      vc g d a₁ a₂ b₁ → vc g d a₁' a₂' b₁' →
      log (qw g d a₁ a₂ b₁ / qu g d a₁ a₂ b₁) ≤
        log (qw g d a₁' a₂' b₁' / qu g d a₁' a₂' b₁') →
      a₁ = a₁' ∧ a₂ = a₂' ∧ b₁ = b₁' := by
    intro a₁ a₂ b₁ a₁' a₂' b₁' ⟨ha₂, ha21, ha₁, hb₁, eq1, eq2, eq3⟩
      ⟨ha₂', ha21', ha₁', hb₁', eq1', eq2', eq3'⟩ hle
    let dlR := log (qw g d a₁' a₂' b₁' / qu g d a₁' a₂' b₁') -
      log (qw g d a₁ a₂ b₁ / qu g d a₁ a₂ b₁)
    obtain ⟨c₁, hc₁, hm1⟩ := zcy hg (ql (1 - b₁)) (ql (1 - b₁'))
    obtain ⟨c₂, hc₂, hm2⟩ := kj hg (ql (1 - b₁)) (ql (1 - b₁'))
    obtain ⟨k₁, k₂, hk₁, hk₂, hksum, hm3⟩ := wb hd
      (zfv ⟨by linarith, by linarith⟩ ⟨by linarith, by linarith⟩ (by linarith) :
        ql (1 - a₁) < ql (1 - a₂))
      (zfv ⟨by linarith, by linarith⟩ ⟨by linarith, by linarith⟩ (by linarith) :
        ql (1 - a₁') < ql (1 - a₂'))
    let μ := 1 - d; let lam := 1 - g; let du := ql (1 - b₁') - ql (1 - b₁)
    let dv₁ := ql (1 - a₁') - ql (1 - a₁); let dv₂ := ql (1 - a₂') - ql (1 - a₂)
    have hμ : 0 < μ := sub_pos.mpr hd.2; have hlam : 0 < lam := sub_pos.mpr hg.2
    have e1 : μ * dv₁ = dlR - c₁ * du := by linarith
    have e2 : μ * dv₂ = dlR - c₂ * du := by linarith
    have e3 : lam * du = dlR - k₁ * dv₁ - k₂ * dv₂ := by linarith
    have hdu_eq : (μ * lam - (k₁ * c₁ + k₂ * c₂)) * du = (μ - (k₁ + k₂)) * dlR := by
      linear_combination μ * e3 - k₁ * e1 - k₂ * e2
    have hkc : k₁ * c₁ + k₂ * c₂ < (k₁ + k₂) * lam := by
      linarith [mul_lt_mul_of_pos_left hc₁.2 hk₁, mul_lt_mul_of_pos_left hc₂.2 hk₂]
    have hcp : 0 < μ * lam - (k₁ * c₁ + k₂ * c₂) := by linarith [mul_lt_mul_of_pos_right hksum hlam]
    rcases eq_or_lt_of_le (show 0 ≤ dlR from sub_nonneg.mpr hle) with h0 | hdlR
    · have hdu0 : du = 0 :=
        (mul_eq_zero.mp (by rw [hdu_eq, ← h0, mul_zero])).resolve_left hcp.ne'
      have hdv10 : dv₁ = 0 :=
        (mul_eq_zero.mp (by rw [e1, ← h0, hdu0]; ring)).resolve_left hμ.ne'
      have hdv20 : dv₂ = 0 :=
        (mul_eq_zero.mp (by rw [e2, ← h0, hdu0]; ring)).resolve_left hμ.ne'
      have hi : ∀ x y : ℝ, x ∈ Ioo 0 1 → y ∈ Ioo 0 1 → ql (1 - y) - ql (1 - x) = 0 →
          x = y := fun x y hx hy hz => by
        have := congrArg qq (sub_eq_zero.mp hz)
        rw [zj ⟨sub_pos.mpr hy.2, by linarith [hy.1]⟩,
          zj ⟨sub_pos.mpr hx.2, by linarith [hx.1]⟩] at this; linarith
      exact ⟨hi _ _ ⟨ha₂.trans ha21, ha₁⟩ ⟨ha₂'.trans ha21', ha₁'⟩ hdv10,
        hi _ _ ⟨ha₂, ha21.trans ha₁⟩ ⟨ha₂', ha21'.trans ha₁'⟩ hdv20, hi _ _ hb₁ hb₁' hdu0⟩
    · exfalso
      have hdu : 0 < du := pos_of_mul_pos_right (hdu_eq ▸ mul_pos (by linarith) hdlR) hcp.le
      have hlu : lam * du < dlR := lt_of_mul_lt_mul_left (a := μ * lam - (k₁ * c₁ + k₂ * c₂))
        (by linarith [congrArg (lam * ·) hdu_eq, mul_lt_mul_of_pos_right hkc hdlR]) hcp.le
      have hlo : ∀ x y : ℝ, x ∈ Ioo 0 1 → y ∈ Ioo 0 1 → 0 < ql (1 - y) - ql (1 - x) →
          y < x := fun x y hx hy hp => by
        have := vj (sub_pos.mp hp)
        rw [zj ⟨sub_pos.mpr hx.2, by linarith [hx.1]⟩,
          zj ⟨sub_pos.mpr hy.2, by linarith [hy.1]⟩] at this; linarith
      have hb_lt := hlo _ _ hb₁ hb₁' hdu
      have ha1_lt := hlo _ _ ⟨ha₂.trans ha21, ha₁⟩ ⟨ha₂'.trans ha21', ha₁'⟩
        (pos_of_mul_pos_right (by linarith [e1, mul_lt_mul_of_pos_right hc₁.2 hdu]) hμ.le)
      have ha2_lt := hlo _ _ ⟨ha₂, ha21.trans ha₁⟩ ⟨ha₂', ha21'.trans ha₁'⟩
        (pos_of_mul_pos_right (by linarith [e2, mul_lt_mul_of_pos_right hc₂.2 hdu]) hμ.le)
      have hmn : ∀ {x₁ x₂ y x₁' x₂' y' : ℝ}, 0 < x₂' → x₂' < x₁' → x₂' < x₂ → x₁' < x₁ →
          x₂ < x₁ → 0 < y' → y' < y → y < 1 →
          x₂' ^ d + (x₁' ^ d - x₂' ^ d) * y' ^ g < x₂ ^ d + (x₁ ^ d - x₂ ^ d) * y ^ g := by
        intro x₁ x₂ y x₁' x₂' y' hx2' _ hx2l hx1l hx21 hy' hyl hy1
        have r1 := rpow_lt_rpow (by linarith) hx1l hd.1; have r2 := rpow_lt_rpow hx2'.le hx2l hd.1
        linarith [mul_lt_mul_of_pos_left r2 (sub_pos.mpr (rpow_lt_one hy'.le (hyl.trans hy1) hg.1)),
          mul_lt_mul_of_pos_left r1 (rpow_pos_of_pos hy' g),
          mul_lt_mul_of_pos_left (rpow_lt_rpow hy'.le hyl hg.1)
            (sub_pos.mpr (rpow_lt_rpow (by linarith) hx21 hd.1))]
      have hnum : qw g d a₁' a₂' b₁' < qw g d a₁ a₂ b₁ :=
        hmn ha₂' ha21' ha2_lt ha1_lt ha21 hb₁'.1 hb_lt hb₁.2
      have hden : qu g d a₁ a₂ b₁ < qu g d a₁' a₂' b₁' :=
        hmn (sub_pos.mpr ha₁) (by linarith) (by linarith) (by linarith) (by linarith)
          (sub_pos.mpr hb₁.2) (by linarith) (by linarith [hb₁'.1])
      have hNp' := zas (g := g) hd.1 ha₂' ha21'.le hb₁'.1.le
      have hDp := wr (g := g) hd.1 ha21.le ha₁ hb₁.2.le
      have hDp' := wr (g := g) hd.1 ha21'.le ha₁' hb₁'.2.le
      linarith [log_lt_log (div_pos hNp' hDp')
        ((div_lt_div_iff₀ hDp' hDp).mpr (mul_lt_mul'' hnum hden hNp'.le hDp.le))]
  rcases le_total (log (qw g d s₁ s₂ t₁ / qu g d s₁ s₂ t₁))
      (log (qw g d s₁' s₂' t₁' / qu g d s₁' s₂' t₁')) with hle | hle
  · exact hstep h h' hle
  · rcases hstep h' h hle with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl⟩

private lemma ko {s r c₀ d₀ X Y N D : ℝ} (hs : s ∈ Ioo 0 1) (hr : r ∈ Ioo 0 1)
    (hX : 0 < X) (hY : 0 < Y) (hN : 0 < N) (hD : 0 < D) (heN : c₀ + s ^ r * X = N)
    (heD : d₀ + (1 - s) ^ r * Y = D)
    (hmax : IsLocalMax (fun w => (c₀ + w ^ r * X) * (d₀ + (1 - w) ^ r * Y)) s) :
    (1 - r) * ql (1 - s) = log (N / D) + log (Y / X) := by
  have h1s : 0 < 1 - s := sub_pos.mpr hs.2
  have dN : HasDerivAt (fun w => c₀ + w ^ r * X) (r * s ^ (r - 1) * X) s := by
    simpa using ((hasDerivAt_rpow_const (p := r) (Or.inl hs.1.ne')).mul_const X).const_add c₀
  have dD : HasDerivAt (fun w => d₀ + (1 - w) ^ r * Y) (-(r * (1 - s) ^ (r - 1) * Y)) s :=
    ((((hasDerivAt_rpow_const (p := r) (Or.inl h1s.ne')).comp s
      ((hasDerivAt_id s).const_sub 1)).mul_const Y).const_add d₀).congr_deriv (by ring)
  have h0 := hmax.hasDerivAt_eq_zero (dN.mul dD); rw [heN, heD] at h0
  have hcore : s ^ (r - 1) * X * D = (1 - s) ^ (r - 1) * Y * N := by
    rcases mul_eq_zero.mp (show r * (s ^ (r - 1) * X * D - (1 - s) ^ (r - 1) * Y * N) = 0 by
      linarith) with h | h <;> linarith [hr.1]
  have hsp : ∀ u : ℝ, 0 < u → u ^ (r - 1) * u ^ (1 - r) = 1 := fun u hu => by
    rw [← rpow_add hu, sub_add_sub_cancel', sub_self, rpow_zero]
  have hrat : ((1 - s) / s) ^ (1 - r) = N / D * (Y / X) := by
    rw [div_rpow h1s.le hs.1.le, div_eq_iff (rpow_pos_of_pos hs.1 _).ne']
    have hm := congrArg (fun z => z * s ^ (1 - r) * (1 - s) ^ (1 - r)) hcore
    have e1 : s ^ (r - 1) * X * D * s ^ (1 - r) * (1 - s) ^ (1 - r) =
      (s ^ (r - 1) * s ^ (1 - r)) * (1 - s) ^ (1 - r) * X * D := by ring
    have e2 : (1 - s) ^ (r - 1) * Y * N * s ^ (1 - r) * (1 - s) ^ (1 - r) =
      ((1 - s) ^ (r - 1) * (1 - s) ^ (1 - r)) * s ^ (1 - r) * Y * N := by ring
    rw [e1, e2, hsp s hs.1, hsp _ h1s, one_mul, one_mul] at hm
    have := hD.ne'; have := hX.ne'; field_simp; linarith
  have hlg := congrArg log hrat
  rw [log_rpow (div_pos h1s hs.1), log_mul (div_pos hN hD).ne' (div_pos hY hX).ne'] at hlg
  unfold ql; rwa [sub_sub_cancel]

private lemma zdx (r c : ℝ) :
    HasDerivAt (fun τ : ℝ => (1 - c * τ) ^ r) (-r * c) 0 :=
  (((hasDerivAt_const (0 : ℝ) (1 : ℝ)).sub ((hasDerivAt_id (0 : ℝ)).const_mul c)).rpow_const
    (p := r) (Or.inl (by norm_num))).congr_deriv (by simp [mul_comm])

private lemma zdw {g d : ℝ} (hg : g ∈ Ioo 0 1) (hd : d ∈ Ioo 0 1) :
    ∃ s₁ s₂ t₁ : ℝ, vc g d s₁ s₂ t₁ ∧
      (∀ a₁ a₂ b₁ : ℝ, 0 ≤ a₂ → a₂ ≤ a₁ → a₁ ≤ 1 → b₁ ∈ Icc 0 1 →
        qr g d a₁ a₂ b₁ ≤ qr g d s₁ s₂ t₁) ∧
      (∀ x y : ℝ, x ∈ Icc 0 1 → y ∈ Icc 0 1 → qz g d x y < qr g d s₁ s₂ t₁) := by
  let K : Set (ℝ × ℝ × ℝ) := {p | 0 ≤ p.2.1 ∧ p.2.1 ≤ p.1 ∧ p.1 ≤ 1 ∧ 0 ≤ p.2.2 ∧ p.2.2 ≤ 1}
  have hKc : IsCompact K :=
    (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)).of_isClosed_subset
    ((isClosed_le continuous_const (continuous_fst.comp continuous_snd)).inter
      ((isClosed_le (continuous_fst.comp continuous_snd) continuous_fst).inter
        ((isClosed_le continuous_fst continuous_const).inter
          ((isClosed_le continuous_const (continuous_snd.comp continuous_snd)).inter
            (isClosed_le (continuous_snd.comp continuous_snd) continuous_const)))))
    fun _ ⟨h1, h2, h3, h4, h5⟩ => ⟨⟨h1.trans h2, h3⟩, ⟨h1, h2.trans h3⟩, ⟨h4, h5⟩⟩
  have hcont : ContinuousOn (fun p : ℝ × ℝ × ℝ => qr g d p.1 p.2.1 p.2.2) K := by
    have rp : ∀ {f : ℝ × ℝ × ℝ → ℝ} (r : ℝ), 0 ≤ r → Continuous f →
        ContinuousOn (fun p => f p ^ r) K := fun r hr hf =>
      hf.continuousOn.rpow_const fun _ _ => Or.inr hr
    have c1 : Continuous fun p : ℝ × ℝ × ℝ => p.1 := continuous_fst
    have c2 : Continuous fun p : ℝ × ℝ × ℝ => p.2.1 := continuous_fst.comp continuous_snd
    have c3 : Continuous fun p : ℝ × ℝ × ℝ => p.2.2 := continuous_snd.comp continuous_snd
    exact ((rp d hd.1.le c2).add (((rp d hd.1.le c1).sub (rp d hd.1.le c2)).mul
      (rp g hg.1.le c3))).mul ((rp d hd.1.le (continuous_const.sub c1)).add
        (((rp d hd.1.le (continuous_const.sub c2)).sub (rp d hd.1.le (continuous_const.sub c1))).mul
          (rp g hg.1.le (continuous_const.sub c3))))
  obtain ⟨⟨s₁, s₂, t₁⟩, ⟨hs₂0, hs21, hs₁1, ht₁0, ht₁1⟩, hmax⟩ :=
    hKc.exists_isMaxOn ⟨(2 / 3, 1 / 3, 1 / 2), by simp only [K, mem_ofPred]; norm_num⟩ hcont
  have hle : ∀ a₁ a₂ b₁, 0 ≤ a₂ → a₂ ≤ a₁ → a₁ ≤ 1 → b₁ ∈ Icc 0 1 →
      qr g d a₁ a₂ b₁ ≤ qr g d s₁ s₂ t₁ :=
    fun a₁ a₂ b₁ h1 h2 h3 h4 => @hmax (a₁, a₂, b₁) ⟨h1, h2, h3, h4.1, h4.2⟩
  have hbeat : ((1 / 2 : ℝ) ^ d) ^ 2 < qr g d s₁ s₂ t₁ := by
    let c : ℝ := (1 / 2 : ℝ) ^ g
    have hc : 1 / 2 < c := by
      simpa [c] using
        rpow_lt_rpow_of_exponent_gt (x := (1 / 2 : ℝ)) (by norm_num) (by norm_num) hg.2
    let F (ε : ℝ) : ℝ := (1 / 2 - ε) ^ d + ((1 / 2 + ε) ^ d - (1 / 2 - ε) ^ d) * c
    have hm : HasDerivAt (fun ε : ℝ => (1 / 2 - ε) ^ d) (-d * (1 / 2) ^ (d - 1)) 0 :=
      ((hasDerivAt_rpow_const (p := d) (x := (1 / 2 : ℝ) - 0) (Or.inl (by norm_num))).comp (0 : ℝ)
        ((hasDerivAt_const (0 : ℝ) (1 / 2 : ℝ)).sub (hasDerivAt_id 0))).congr_deriv (by simp)
    have hp : HasDerivAt (fun ε : ℝ => (1 / 2 + ε) ^ d) (d * (1 / 2) ^ (d - 1)) 0 :=
      ((hasDerivAt_rpow_const (p := d) (x := (1 / 2 : ℝ) + 0) (Or.inl (by norm_num))).comp (0 : ℝ)
        ((hasDerivAt_const (0 : ℝ) (1 / 2 : ℝ)).add (hasDerivAt_id 0))).congr_deriv (by simp)
    have hdF : HasDerivAt F (d * (1 / 2 : ℝ) ^ (d - 1) * (2 * c - 1)) 0 :=
      (hm.add ((hp.sub hm).mul_const c)).congr_deriv (by ring)
    have hdp : 0 < d * (1 / 2 : ℝ) ^ (d - 1) * (2 * c - 1) :=
      mul_pos (mul_pos hd.1 (rpow_pos_of_pos (by norm_num) _)) (by linarith)
    have hev : ∀ᶠ ε in nhdsWithin (0 : ℝ) (Ioi 0), ε ∈ Ioo 0 (1 / 4) ∧ F 0 < F ε := by
      filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iio_mem_nhds (by norm_num : (0 : ℝ) <
        1 / 4)),
        (tendsto_nhdsWithin_mono_left (fun x (hx : x ∈ Ioi (0 : ℝ)) => hx.ne')
          (hasDerivAt_iff_tendsto_slope.mp hdF)).eventually (Ioi_mem_nhds hdp)] with ε h1 h2 h3
      rw [slope_def_field, sub_zero, lt_div_iff₀ h1] at h3
      exact ⟨⟨h1, h2⟩, by linarith [mul_pos hdp h1]⟩
    obtain ⟨ε, ⟨hε0, hε4⟩, hFg⟩ := (hev.and self_mem_nhdsWithin).exists.imp fun _ h => h.1
    rw [show F 0 = (1 / 2 : ℝ) ^ d by simp [F]] at hFg
    refine lt_of_lt_of_le (pow_lt_pow_left₀ hFg (by positivity) (by norm_num)) ?_
    refine (le_of_eq ?_).trans (hle (1 / 2 + ε) (1 / 2 - ε) (1 / 2) (by linarith) (by linarith)
      (by linarith) ⟨by norm_num, by norm_num⟩)
    unfold qr qw qu; dsimp only [F, c]
    rw [show 1 - (1 / 2 + ε) = 1 / 2 - ε by ring, show 1 - (1 / 2 - ε) = 1 / 2 + ε by ring,
      show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num]; ring
  have hdub : ∀ s ∈ Icc (0 : ℝ) 1, s ^ d * (1 - s) ^ d ≤ ((1 / 2 : ℝ) ^ d) ^ 2 := fun s hs => by
    rw [← mul_rpow hs.1 (sub_nonneg.mpr hs.2), sq, ← mul_rpow (by norm_num) (by norm_num)]
    exact rpow_le_rpow (mul_nonneg hs.1 (sub_nonneg.mpr hs.2))
      (by nlinarith [sq_nonneg (s - 1 / 2)]) hd.1.le
  have hpmax : 0 < qr g d s₁ s₂ t₁ := lt_of_le_of_lt (by positivity) hbeat
  have hno1 : ∀ x ∈ Icc (0 : ℝ) 1, ∀ y ∈ Icc (0 : ℝ) 1, qr g d 1 x y < qr g d s₁ s₂ t₁ := by
    intro x hx y hy; refine lt_of_le_of_ne (hle 1 x y hx.1 hx.2 le_rfl hy) fun heq => ?_
    rcases eq_or_lt_of_le hx.2 with rfl | hx1
    · rw [show qr g d 1 1 y = 0 by simp [qr, qu, zero_rpow hd.1.ne']] at heq; linarith
    rcases eq_or_lt_of_le hy.2 with rfl | hy1
    · rw [show qr g d 1 x 1 = 0 by
        simp [qr, qu, zero_rpow hg.1.ne', zero_rpow hd.1.ne']] at heq; linarith
    rcases eq_or_lt_of_le hy.1 with rfl | hy0
    · have : qr g d 1 x 0 = x ^ d * (1 - x) ^ d := by
        unfold qr qw qu; simp [zero_rpow hg.1.ne', zero_rpow hd.1.ne']
      linarith [hdub x hx]
    rcases eq_or_lt_of_le hx.1 with rfl | hx0
    · obtain ⟨ε, hε, hgt⟩ := qby hd (rpow_pos_of_pos hy0 g)
        (sub_pos.mpr (rpow_lt_one hy0.le hy1 hg.1))
        (show 0 < (1 - 1 * (0 : ℝ)) ^ d * (1 - y) ^ g by
          simp [rpow_pos_of_pos (sub_pos.mpr hy1) g])
        ((zdx d 1).mul_const ((1 - y) ^ g))
      have h1 := hle 1 ε y hε.1.le hε.2.le le_rfl hy; unfold qr qw qu at h1 heq
      simp only [sub_self, zero_rpow hd.1.ne', one_rpow, one_mul, mul_zero,
        sub_zero, zero_add] at h1 heq hgt
      linarith
    · have hr : 0 < 1 - x := sub_pos.mpr hx1
      obtain ⟨τ, hτ, hgt⟩ := qby hd
        (mul_pos (rpow_pos_of_pos hr d) (rpow_pos_of_pos (sub_pos.mpr hy1) g))
        (mul_pos (sub_pos.mpr (rpow_lt_one (sub_pos.mpr hy1).le (sub_lt_self 1 hy0) hg.1))
          (rpow_pos_of_pos hr d))
        (show 0 < x ^ d + ((1 - (1 - x) * 0) ^ d - x ^ d) * y ^ g by
          simp only [mul_zero, sub_zero, one_rpow]
          exact add_pos (rpow_pos_of_pos hx0 d)
            (mul_pos (sub_pos.mpr (rpow_lt_one hx0.le hx1 hd.1)) (rpow_pos_of_pos hy0 g)))
        ((((zdx d (1 -
          x)).sub_const (x ^ d)).mul_const (y ^ g)).const_add _)
      have h1 := hle (1 - (1 - x) * τ) x y hx0.le (by nlinarith [hτ.2]) (by nlinarith [hτ.1]) hy
      have e1 : qr g d (1 - (1 - x) * τ) x y = ((1 - x) ^ d * (1 - y) ^ g +
          (1 - (1 - y) ^ g) * (1 - x) ^ d * τ ^ d) * (x ^ d + ((1 - (1 - x) * τ) ^ d - x ^ d) *
            y ^ g) := by
        unfold qr qw qu
        rw [show 1 - (1 - (1 - x) * τ) = (1 - x) * τ by ring, mul_rpow hr.le hτ.1.le]; ring
      have e0 : qr g d 1 x y = (1 - x) ^ d * (1 - y) ^ g *
          (x ^ d + ((1 - (1 - x) * 0) ^ d - x ^ d) * y ^ g) := by
        unfold qr qw qu; simp [zero_rpow hd.1.ne']; ring
      linarith
  have hs₁ : s₁ < 1 := lt_of_le_of_ne hs₁1 fun h =>
    (h ▸ hno1 s₂ ⟨hs₂0, h ▸ hs21⟩ t₁ ⟨ht₁0, ht₁1⟩).false
  have hs₂ : 0 < s₂ := lt_of_le_of_ne hs₂0 fun h => by
    have hf : qr g d s₁ 0 t₁ = qr g d 1 (1 - s₁) (1 - t₁) := by
      unfold qr qw qu; simp [zero_rpow hd.1.ne']; ring
    linarith [h ▸ hf, hno1 (1 - s₁) ⟨by linarith, by linarith⟩ (1 - t₁) ⟨by linarith, by linarith⟩]
  have hs21' : s₂ < s₁ := lt_of_le_of_ne hs21 fun h => by
    have : qr g d s₁ s₂ t₁ = s₁ ^ d * (1 - s₁) ^ d :=
      by unfold qr qw qu; rw [h]; ring
    linarith [hdub s₁ ⟨hs₂.le.trans hs21, hs₁1⟩]
  have ht₁ : t₁ ∈ Ioo 0 1 := ⟨lt_of_le_of_ne ht₁0 fun h => by
       have : qr g d s₁ s₂ 0 = s₂ ^ d * (1 - s₂) ^ d := by
         unfold qr qw qu; simp [zero_rpow hg.1.ne']
       linarith [h ▸ this, hdub s₂ ⟨hs₂0, hs21.trans hs₁1⟩],
     lt_of_le_of_ne ht₁1 fun h => by
       have : qr g d s₁ s₂ t₁ = s₁ ^ d * (1 - s₁) ^ d := by
         rw [h]; unfold qr qw qu; simp [zero_rpow hg.1.ne']
       linarith [hdub s₁ ⟨hs₂0.trans hs21, hs₁1⟩]⟩
  have hNp := zas (g := g) hd.1 hs₂ hs21'.le ht₁.1.le
  have hDp := wr (g := g) hd.1 hs21'.le hs₁ ht₁.2.le
  have h1t : 1 - t₁ ∈ Ioo 0 1 := ⟨sub_pos.mpr ht₁.2, sub_lt_self 1 ht₁.1⟩
  refine ⟨s₁, s₂, t₁, ⟨hs₂, hs21', hs₁, ht₁, ?_, ?_, ?_⟩, hle,
    fun x y hx hy => zhv g x y hd.1 ▸ hno1 x hx y hy⟩
  · have h := ko (c₀ := s₂ ^ d * (1 - t₁ ^ g)) (d₀ := (1 - s₂) ^ d * (1 - t₁) ^ g)
      ⟨hs₂.trans hs21', hs₁⟩ hd (rpow_pos_of_pos ht₁.1 g)
      (sub_pos.mpr (rpow_lt_one h1t.1.le h1t.2 hg.1)) hNp hDp
      (by unfold qw; ring) (by unfold qu; ring)
      (by filter_upwards [Ioo_mem_nhds hs21' hs₁] with a ha
          have e : ∀ w, (s₂ ^ d * (1 - t₁ ^ g) + w ^ d * t₁ ^ g) *
            ((1 - s₂) ^ d * (1 - t₁) ^ g + (1 - w) ^ d * (1 - (1 - t₁) ^ g)) = qr g d w s₂ t₁ :=
            fun _ => by unfold qr qw qu; ring
          rw [e, e]; exact hle a s₂ t₁ hs₂0 ha.1.le ha.2.le ⟨ht₁0, ht₁1⟩)
    unfold vr; rwa [zj h1t, sub_sub_cancel]
  · have h := ko (c₀ := s₁ ^ d * t₁ ^ g) (d₀ := (1 - s₁) ^ d * (1 - (1 - t₁) ^ g))
      ⟨hs₂, hs21'.trans hs₁⟩ hd
      (sub_pos.mpr (rpow_lt_one ht₁.1.le ht₁.2 hg.1)) (rpow_pos_of_pos h1t.1 g) hNp hDp
      (by unfold qw; ring) (by unfold qu; ring)
      (by filter_upwards [Ioo_mem_nhds hs₂ hs21'] with a ha
          have e : ∀ w, (s₁ ^ d * t₁ ^ g + w ^ d * (1 - t₁ ^ g)) *
            ((1 - s₁) ^ d * (1 - (1 - t₁) ^ g) + (1 - w) ^ d * (1 - t₁) ^ g) = qr g d s₁ w t₁ :=
            fun _ => by unfold qr qw qu; ring
          rw [e, e]; exact hle s₁ a t₁ ha.1.le ha.2.le hs₁1 ⟨ht₁0, ht₁1⟩)
    unfold zz; rwa [zj h1t, sub_sub_cancel]
  · have h := ko (c₀ := s₂ ^ d) (d₀ := (1 - s₁) ^ d) ht₁ hg
      (sub_pos.mpr (rpow_lt_rpow hs₂.le hs21' hd.1))
      (sub_pos.mpr (rpow_lt_rpow (sub_pos.mpr hs₁).le (sub_lt_sub_left hs21' 1) hd.1)) hNp hDp
      (by unfold qw; ring) (by unfold qu; ring)
      (by filter_upwards [Ioo_mem_nhds ht₁.1 ht₁.2] with b hb
          have e : ∀ w, (s₂ ^ d + w ^ g * (s₁ ^ d - s₂ ^ d)) *
            ((1 - s₁) ^ d + (1 - w) ^ g * ((1 - s₂) ^ d - (1 - s₁) ^ d)) = qr g d s₁ s₂ w :=
            fun _ => by unfold qr qw qu; ring
          rw [e, e]; exact hle s₁ s₂ b hs₂0 hs21 hs₁1 ⟨hb.1.le, hb.2.le⟩)
    unfold xm; rwa [zj ⟨sub_pos.mpr hs₁, sub_lt_self 1 (hs₂.trans hs21')⟩,
      zj ⟨sub_pos.mpr (hs21'.trans hs₁), sub_lt_self 1 hs₂⟩,
      sub_sub_cancel, sub_sub_cancel]

private lemma zgk {g d s₁ s₂ t₁ x y : ℝ}
    (hg : g ∈ Ioo 0 1) (hd : d ∈ Ioo 0 1) (hstat : vc g d s₁ s₂ t₁)
    (hx : x ∈ Icc 0 1) (hy : y ∈ Icc 0 1) :
    qz g d x y < qr g d s₁ s₂ t₁ := by
  obtain ⟨a₁, a₂, b₁, ha_stat, _, hgt⟩ := zdw hg hd
  rcases zgm hg hd hstat ha_stat with ⟨rfl, rfl, rfl⟩; exact hgt x y hx hy

private def ki (g d s₁ s₂ t₁ t₂ : ℝ) : Prop :=
  0 < s₂ ∧ s₂ < s₁ ∧ s₁ < 1 ∧ 0 < t₂ ∧ t₂ < t₁ ∧ t₁ < 1 ∧
  (1 - d) * ql (1 - s₁) = log (ze g d s₁ s₂ t₁ t₂ / zf g d s₁ s₂ t₁ t₂) +
      xm g (ql (1 - t₁)) (ql (1 - t₂)) ∧
  (1 - d) * ql (1 - s₂) = log (ze g d s₁ s₂ t₁ t₂ / zf g d s₁ s₂ t₁ t₂) +
      zz g (ql (1 - t₁)) ∧
  (1 - g) * ql (1 - t₁) = log (ze g d s₁ s₂ t₁ t₂ / zf g d s₁ s₂ t₁ t₂) +
      xm d (ql (1 - s₁)) (ql (1 - s₂)) ∧
  (1 - g) * ql (1 - t₂) = log (ze g d s₁ s₂ t₁ t₂ / zf g d s₁ s₂ t₁ t₂) +
      zz d (ql (1 - s₁))

private lemma zbm {g d s₁ s₂ t₁ t₂ : ℝ} (hd : 0 < d)
    (hs₂ : 0 < s₂) (h21 : s₂ < s₁) (hs₁ : s₁ < 1) (ht₂ : 0 < t₂) (ht21 : t₂ < t₁) :
    0 < ze g d s₁ s₂ t₁ t₂ := by
  unfold ze; have h1 : 0 < s₂ ^ d := rpow_pos_of_pos hs₂ d
  have h2 : 0 < (s₁ ^ d - s₂ ^ d) * t₁ ^ g := mul_pos (sub_pos.mpr (rpow_lt_rpow hs₂.le h21 hd))
      (rpow_pos_of_pos (lt_trans ht₂ ht21) g)
  have h3 : 0 < (1 - s₁ ^ d) * t₂ ^ g :=
    mul_pos (sub_pos.mpr (rpow_lt_one (lt_trans hs₂ h21).le hs₁ hd)) (rpow_pos_of_pos ht₂ g)
  linarith

private lemma qck {g d s₁ s₂ t₁ t₂ : ℝ} (hd : 0 < d)
    (h21 : s₂ < s₁) (hs₁ : s₁ < 1) (ht21 : t₂ < t₁) (ht₁ : t₁ < 1) :
    0 < zf g d s₁ s₂ t₁ t₂ := by
  unfold zf
  have h1 : 0 < (1 - s₁) ^ d * (1 - t₂) ^ g :=
    mul_pos (rpow_pos_of_pos (sub_pos.mpr hs₁) d) (rpow_pos_of_pos (by linarith) g)
  have h2 : 0 < ((1 - s₂) ^ d - (1 - s₁) ^ d) * (1 - t₁) ^ g :=
    mul_pos (sub_pos.mpr (rpow_lt_rpow (sub_pos.mpr hs₁).le (by linarith) hd))
      (rpow_pos_of_pos (sub_pos.mpr ht₁) g)
  linarith

private lemma zgb {g d s₁ s₂ t₁ t₂ s₁' s₂' t₁' t₂' : ℝ}
    (hg : g ∈ Ioo 0 1) (hd : d ∈ Ioo 0 1)
    (h : ki g d s₁ s₂ t₁ t₂) (h' : ki g d s₁' s₂' t₁' t₂') :
    s₁ = s₁' ∧ s₂ = s₂' ∧ t₁ = t₁' ∧ t₂ = t₂' := by
  have lgt_lt : ∀ {x y : ℝ}, 0 < y → y < x → x < 1 → ql (1 - x) < ql (1 - y) :=
    fun hy hyx hx => zfv ⟨sub_pos.mpr hx, sub_lt_self 1 (hy.trans hyx)⟩
      ⟨sub_pos.mpr (hyx.trans hx), sub_lt_self 1 hy⟩ (sub_lt_sub_left hyx 1)
  have hno : ∀ {a₁ a₂ b₁ b₂ a₁' a₂' b₁' b₂' : ℝ}, ki g d a₁ a₂ b₁ b₂ →
      ki g d a₁' a₂' b₁' b₂' →
      ¬log (ze g d a₁ a₂ b₁ b₂ / zf g d a₁ a₂ b₁ b₂) <
        log (ze g d a₁' a₂' b₁' b₂' / zf g d a₁' a₂' b₁' b₂') := by
    rintro a₁ a₂ b₁ b₂ a₁' a₂' b₁' b₂' ⟨ha₂, ha21, ha₁, hb₂, hb21, hb₁, ev2, ev3, eu2, eu3⟩
      ⟨ha₂', ha21', ha₁', hb₂', hb21', hb₁', ev2', ev3', eu2', eu3'⟩ hlt
    obtain ⟨c₁₁, c₁₂, hc₁₁, hc₁₂, hcs, mv2⟩ :=
      wb hg (lgt_lt hb₂ hb21 hb₁) (lgt_lt hb₂' hb21' hb₁')
    obtain ⟨c₂₁, hc₂₁, mv3⟩ := kj hg (ql (1 - b₁)) (ql (1 - b₁'))
    obtain ⟨k₁₁, k₁₂, hk₁₁, hk₁₂, hks, mu2⟩ :=
      wb hd (lgt_lt ha₂ ha21 ha₁) (lgt_lt ha₂' ha21' ha₁')
    obtain ⟨k₂₁, hk₂₁, mu3⟩ := kj hd (ql (1 - a₁)) (ql (1 - a₁'))
    let dl := log (ze g d a₁' a₂' b₁' b₂' / zf g d a₁' a₂' b₁' b₂') -
      log (ze g d a₁ a₂ b₁ b₂ / zf g d a₁ a₂ b₁ b₂)
    have hdl : 0 < dl := sub_pos.mpr hlt
    have hmp : ∀ {L M x₁ x₂ y₁ y₂ p₁ p₂ p₃ q₁ q₂ q₃ : ℝ},
        0 < L → 0 < M → 0 < p₁ → 0 < p₂ → p₁ + p₂ < L → 0 < p₃ → p₃ < L →
        0 < q₁ → 0 < q₂ → q₁ + q₂ < M → 0 < q₃ → q₃ < M →
        M * y₁ = dl - p₁ * x₁ - p₂ * x₂ → M * y₂ = dl - p₃ * x₁ →
        L * x₁ = dl - q₁ * y₁ - q₂ * y₂ → L * x₂ = dl - q₃ * y₁ → 0 < x₁ ∧ 0 < x₂ := by
      intro L M x₁ x₂ y₁ y₂ p₁ p₂ p₃ q₁ q₂ q₃ hL _ hp₁ hp₂ hps hp₃ hp₃L hq₁ hq₂ hqs hq₃ hq₃M
        ey1 ey2 ex1 ex2
      have hmin : 0 < min x₁ x₂ := by_contra fun hle => by
        have hm := le_of_not_gt hle; rcases min_cases x₁ x₂ with ⟨he, h12⟩ | ⟨he, h21⟩
        · have e : M * L * x₁ = (M - (q₁ + q₂)) * dl + (q₁ * p₁ + q₂ * p₃) * x₁ + q₁ * p₂ * x₂ := by
            linarith only [congrArg (M * ·) ex1, congrArg (q₁ * ·) ey1, congrArg (q₂ * ·) ey2]
          have hs : (q₁ * p₁ + q₂ * p₃) + q₁ * p₂ < M * L := calc
            _ = q₁ * (p₁ + p₂) + q₂ * p₃ := by ring
            _ < (q₁ + q₂) * L := by linarith [mul_lt_mul_of_pos_left hps hq₁,
              mul_lt_mul_of_pos_left hp₃L hq₂]
            _ < M * L := mul_lt_mul_of_pos_right hqs hL
          linarith [mul_le_mul_of_nonneg_left h12 (mul_pos hq₁ hp₂).le,
            mul_le_mul_of_nonpos_right hs.le (he ▸ hm), mul_pos (sub_pos.mpr hqs) hdl]
        · have e : M * L * x₂ = (M - q₃) * dl + q₃ * p₁ * x₁ + q₃ * p₂ * x₂ := by
            linarith only [congrArg (M * ·) ex2, congrArg (q₃ * ·) ey1]
          have hs : q₃ * p₁ + q₃ * p₂ < M * L := calc
            _ = q₃ * (p₁ + p₂) := by ring
            _ < q₃ * L := mul_lt_mul_of_pos_left hps hq₃
            _ < M * L := mul_lt_mul_of_pos_right hq₃M hL
          linarith [mul_le_mul_of_nonneg_left h21.le (mul_pos hq₃ hp₁).le,
            mul_le_mul_of_nonpos_right hs.le (he ▸ hm), mul_pos (sub_pos.mpr hq₃M) hdl]
      exact ⟨hmin.trans_le (min_le_left _ _), hmin.trans_le (min_le_right _ _)⟩
    rcases hmp (x₁ := ql (1 - b₁') - ql (1 - b₁)) (x₂ := ql (1 - b₂') - ql (1 - b₂))
      (y₁ := ql (1 - a₁') - ql (1 - a₁)) (y₂ := ql (1 - a₂') - ql (1 - a₂))
      (sub_pos.mpr hg.2) (sub_pos.mpr hd.2) hc₁₁ hc₁₂ hcs hc₂₁.1 hc₂₁.2 hk₁₁ hk₁₂ hks hk₂₁.1 hk₂₁.2
      (by linarith) (by linarith) (by linarith) (by linarith) with ⟨du2, du3⟩
    rcases hmp (x₁ := ql (1 - a₁') - ql (1 - a₁)) (x₂ := ql (1 - a₂') - ql (1 - a₂))
      (y₁ := ql (1 - b₁') - ql (1 - b₁)) (y₂ := ql (1 - b₂') - ql (1 - b₂))
      (sub_pos.mpr hd.2) (sub_pos.mpr hg.2) hk₁₁ hk₁₂ hks hk₂₁.1 hk₂₁.2 hc₁₁ hc₁₂ hcs hc₂₁.1 hc₂₁.2
      (by linarith) (by linarith) (by linarith) (by linarith) with ⟨dv2, dv3⟩
    have lo : ∀ {x y : ℝ}, x ∈ Ioo 0 1 → y ∈ Ioo 0 1 → 0 < ql (1 - y) - ql (1 - x) → y < x :=
      fun hx hy hp => by
        have := vj (sub_pos.mp hp)
        rw [zj ⟨sub_pos.mpr hx.2, sub_lt_self 1 hx.1⟩,
          zj ⟨sub_pos.mpr hy.2, sub_lt_self 1 hy.1⟩] at this; linarith
    have a1l := lo ⟨ha₂.trans ha21, ha₁⟩ ⟨ha₂'.trans ha21', ha₁'⟩ dv2
    have a2l := lo ⟨ha₂, ha21.trans ha₁⟩ ⟨ha₂', ha21'.trans ha₁'⟩ dv3
    have b1l := lo ⟨hb₂.trans hb21, hb₁⟩ ⟨hb₂'.trans hb21', hb₁'⟩ du2
    have b2l := lo ⟨hb₂, hb21.trans hb₁⟩ ⟨hb₂', hb21'.trans hb₁'⟩ du3
    have hNl : ze g d a₁' a₂' b₁' b₂' < ze g d a₁ a₂ b₁ b₂ := by
      unfold ze
      linarith only [mul_lt_mul_of_pos_left (rpow_lt_rpow ha₂'.le a2l hd.1)
          (sub_pos.mpr (rpow_lt_one (hb₂'.trans hb21').le hb₁' hg.1)),
        mul_lt_mul_of_pos_left (rpow_lt_rpow (ha₂'.trans ha21').le a1l hd.1)
          (sub_pos.mpr (rpow_lt_rpow hb₂'.le hb21' hg.1)),
        mul_lt_mul_of_pos_left (rpow_lt_rpow (hb₂'.trans hb21').le b1l hg.1)
          (sub_pos.mpr (rpow_lt_rpow ha₂.le ha21 hd.1)),
        mul_lt_mul_of_pos_left (rpow_lt_rpow hb₂'.le b2l hg.1)
          (sub_pos.mpr (rpow_lt_one (ha₂.trans ha21).le ha₁ hd.1))]
    have hDg : zf g d a₁ a₂ b₁ b₂ < zf g d a₁' a₂' b₁' b₂' := by
      unfold zf
      linarith only [mul_lt_mul_of_pos_left (rpow_lt_rpow (sub_pos.mpr ha₁).le (sub_lt_sub_left a1l
        1) hd.1)
          (sub_pos.mpr (rpow_lt_rpow (sub_pos.mpr hb₁).le (sub_lt_sub_left hb21 1) hg.1)),
        mul_lt_mul_of_pos_left (rpow_lt_rpow (sub_pos.mpr (ha21.trans ha₁)).le (sub_lt_sub_left a2l
          1) hd.1)
          (rpow_pos_of_pos (sub_pos.mpr hb₁) g),
        mul_lt_mul_of_pos_left (rpow_lt_rpow (sub_pos.mpr (hb21.trans hb₁)).le (sub_lt_sub_left b2l
          1) hg.1)
          (rpow_pos_of_pos (sub_pos.mpr ha₁') d),
        mul_lt_mul_of_pos_left (rpow_lt_rpow (sub_pos.mpr hb₁).le (sub_lt_sub_left b1l 1) hg.1)
          (sub_pos.mpr (rpow_lt_rpow (sub_pos.mpr ha₁').le (sub_lt_sub_left ha21' 1) hd.1))]
    have Np' := zbm (g := g) hd.1 ha₂' ha21' ha₁' hb₂' hb21'
    have Dp := qck (g := g) hd.1 ha21 ha₁ hb21 hb₁
    have Dp' := qck (g := g) hd.1 ha21' ha₁' hb21' hb₁'
    exact (log_lt_log (div_pos Np' Dp')
      ((div_lt_div_iff₀ Dp' Dp).mpr (mul_lt_mul'' hNl hDg Np'.le Dp.le))).not_gt hlt
  have heqR := le_antisymm (le_of_not_gt (hno h h')) (le_of_not_gt (hno h' h))
  rcases h with ⟨hs₂, hs21, hs₁, ht₂, ht21, ht₁, ev2, ev3, eu2, eu3⟩
  rcases h' with ⟨hs₂', hs21', hs₁', ht₂', ht21', ht₁', ev2', ev3', eu2', eu3'⟩
  obtain ⟨c₁₁, c₁₂, hc₁₁, hc₁₂, hcs, mv2⟩ :=
    wb hg (lgt_lt ht₂ ht21 ht₁) (lgt_lt ht₂' ht21' ht₁')
  obtain ⟨c₂₁, hc₂₁, mv3⟩ := kj hg (ql (1 - t₁)) (ql (1 - t₁'))
  obtain ⟨k₁₁, k₁₂, hk₁₁, hk₁₂, hks, mu2⟩ :=
    wb hd (lgt_lt hs₂ hs21 hs₁) (lgt_lt hs₂' hs21' hs₁')
  obtain ⟨k₂₁, hk₂₁, mu3⟩ := kj hd (ql (1 - s₁)) (ql (1 - s₁'))
  have hbd : ∀ {r x₁ x₂ y₁ y₂ p₁ p₂ p₃ : ℝ}, 0 < r → 0 < p₁ → 0 < p₂ → 0 < p₃ →
      r * y₁ = -(p₁ * x₁ + p₂ * x₂) → r * y₂ = -(p₃ * x₁) →
      r * max |y₁| |y₂| ≤ max (p₁ + p₂) p₃ * max |x₁| |x₂| := by
    intro r x₁ x₂ y₁ y₂ p₁ p₂ p₃ hr hp₁ hp₂ hp₃ e1 e2
    have hM : 0 ≤ max |x₁| |x₂| := (abs_nonneg _).trans (le_max_left _ _)
    have b1 : r * |y₁| ≤ (p₁ + p₂) * max |x₁| |x₂| := by
      have h := congrArg abs e1; rw [abs_mul, abs_of_pos hr, abs_neg] at h
      have t := abs_add_le (p₁ * x₁) (p₂ * x₂)
      rw [abs_mul, abs_mul, abs_of_pos hp₁, abs_of_pos hp₂] at t
      linarith [mul_le_mul_of_nonneg_left (le_max_left |x₁| |x₂|) hp₁.le,
        mul_le_mul_of_nonneg_left (le_max_right |x₁| |x₂|) hp₂.le]
    have b2 : r * |y₂| ≤ p₃ * max |x₁| |x₂| := by
      have h := congrArg abs e2; rw [abs_mul, abs_of_pos hr, abs_neg, abs_mul, abs_of_pos hp₃] at h
      linarith [mul_le_mul_of_nonneg_left (le_max_left |x₁| |x₂|) hp₃.le]
    rw [mul_max_of_nonneg _ _ hr.le]
    exact max_le (b1.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hM))
      (b2.trans (mul_le_mul_of_nonneg_right (le_max_right _ _) hM))
  let Mu := max |ql (1 - t₁') - ql (1 - t₁)| |ql (1 - t₂') - ql (1 - t₂)|
  let Mv := max |ql (1 - s₁') - ql (1 - s₁)| |ql (1 - s₂') - ql (1 - s₂)|
  have hMv := hbd (x₁ := ql (1 - t₁') - ql (1 - t₁)) (x₂ := ql (1 - t₂') - ql (1 - t₂))
    (y₁ := ql (1 - s₁') - ql (1 - s₁)) (y₂ := ql (1 - s₂') - ql (1 - s₂))
    (sub_pos.mpr hd.2) hc₁₁ hc₁₂ hc₂₁.1 (by linarith) (by linarith)
  have hMu := hbd (x₁ := ql (1 - s₁') - ql (1 - s₁)) (x₂ := ql (1 - s₂') - ql (1 - s₂))
    (y₁ := ql (1 - t₁') - ql (1 - t₁)) (y₂ := ql (1 - t₂') - ql (1 - t₂))
    (sub_pos.mpr hg.2) hk₁₁ hk₁₂ hk₂₁.1 (by linarith) (by linarith)
  change (1 - d) * Mv ≤ _ * Mu at hMv; change (1 - g) * Mu ≤ _ * Mv at hMu
  have hMu0 : Mu = 0 := le_antisymm (le_of_not_gt fun hp => by
    have := max_lt hcs hc₂₁.2; have := max_lt hks hk₂₁.2
    have : 0 ≤ Mv := (abs_nonneg _).trans (le_max_left _ _); nlinarith)
    ((abs_nonneg _).trans (le_max_left _ _))
  have hMv0 : Mv = 0 := le_antisymm (nonpos_of_mul_nonpos_right (by rwa [hMu0, mul_zero] at hMv)
    (sub_pos.mpr hd.2)) ((abs_nonneg _).trans (le_max_left _ _))
  have inj : ∀ {a b : ℝ}, a ∈ Ioo 0 1 → b ∈ Ioo 0 1 → |ql (1 - b) - ql (1 - a)| ≤ 0 → a = b :=
    fun ha hb h0 => by
      have := congrArg qq (sub_eq_zero.mp (abs_nonpos_iff.mp h0))
      rw [zj ⟨sub_pos.mpr hb.2, sub_lt_self 1 hb.1⟩,
        zj ⟨sub_pos.mpr ha.2, sub_lt_self 1 ha.1⟩] at this; linarith
  exact ⟨inj ⟨hs₂.trans hs21, hs₁⟩ ⟨hs₂'.trans hs21', hs₁'⟩ (hMv0 ▸ le_max_left _ _),
    inj ⟨hs₂, hs21.trans hs₁⟩ ⟨hs₂', hs21'.trans hs₁'⟩ (hMv0 ▸ le_max_right _ _),
    inj ⟨ht₂.trans ht21, ht₁⟩ ⟨ht₂'.trans ht21', ht₁'⟩ (hMu0 ▸ le_max_left _ _),
    inj ⟨ht₂, ht21.trans ht₁⟩ ⟨ht₂', ht21'.trans ht₁'⟩ (hMu0 ▸ le_max_right _ _)⟩

private lemma zgj {g d s₁ s₂ t₁ t₂ x y : ℝ}
    (hg : g ∈ Ioo 0 1) (hd : d ∈ Ioo 0 1) (hstat : ki g d s₁ s₂ t₁ t₂)
    (hx : x ∈ Icc 0 1) (hy : y ∈ Icc 0 1) :
    qz g d x y < zh g d s₁ s₂ t₁ t₂ := by
  obtain ⟨p₁, p₂, q₁, hp_s, hp_m, hp_g⟩ := zdw hg hd
  obtain ⟨r₁, r₂, w₁, hr_s, hr_m, _⟩ := zdw hd hg
  let K : Set ((ℝ × ℝ) × (ℝ × ℝ)) :=
    {z | 0 ≤ z.1.2 ∧ z.1.2 ≤ z.1.1 ∧ z.1.1 ≤ 1 ∧ 0 ≤ z.2.2 ∧ z.2.2 ≤ z.2.1 ∧ z.2.1 ≤ 1}
  have hKc : IsCompact K := ((isCompact_Icc.prod isCompact_Icc).prod
    (isCompact_Icc.prod isCompact_Icc)).of_isClosed_subset
    ((isClosed_le continuous_const (continuous_snd.comp continuous_fst)).inter
      ((isClosed_le (continuous_snd.comp continuous_fst) (continuous_fst.comp continuous_fst)).inter
        ((isClosed_le (continuous_fst.comp continuous_fst) continuous_const).inter
          ((isClosed_le continuous_const (continuous_snd.comp continuous_snd)).inter
            ((isClosed_le (continuous_snd.comp continuous_snd)
              (continuous_fst.comp continuous_snd)).inter
              (isClosed_le (continuous_fst.comp continuous_snd) continuous_const))))))
    fun _ ⟨h1, h2, h3, h4, h5, h6⟩ =>
      ⟨⟨⟨h1.trans h2, h3⟩, ⟨h1, h2.trans h3⟩⟩, ⟨⟨h4.trans h5, h6⟩, ⟨h4, h5.trans h6⟩⟩⟩
  have hcont : ContinuousOn (fun z : (ℝ × ℝ) × (ℝ × ℝ) => zh g d z.1.1 z.1.2 z.2.1 z.2.2) K := by
    have rp : ∀ {f : (ℝ × ℝ) × (ℝ × ℝ) → ℝ} (r : ℝ), 0 ≤ r → Continuous f →
        ContinuousOn (fun z => f z ^ r) K := fun r hr hf =>
      hf.continuousOn.rpow_const fun _ _ => Or.inr hr
    have a1 : Continuous fun q : (ℝ × ℝ) × (ℝ × ℝ) => q.1.1 := continuous_fst.comp continuous_fst
    have a2 : Continuous fun q : (ℝ × ℝ) × (ℝ × ℝ) => q.1.2 := continuous_snd.comp continuous_fst
    have b1 : Continuous fun q : (ℝ × ℝ) × (ℝ × ℝ) => q.2.1 := continuous_fst.comp continuous_snd
    have b2 : Continuous fun q : (ℝ × ℝ) × (ℝ × ℝ) => q.2.2 := continuous_snd.comp continuous_snd
    exact (((rp d hd.1.le a2).add (((rp d hd.1.le a1).sub (rp d hd.1.le a2)).mul
      (rp g hg.1.le b1))).add
      ((continuousOn_const.sub (rp d hd.1.le a1)).mul (rp g hg.1.le b2))).mul
      (((rp d hd.1.le (continuous_const.sub a1)).mul (rp g hg.1.le (continuous_const.sub b2))).add
        (((rp d hd.1.le (continuous_const.sub a2)).sub (rp d hd.1.le (continuous_const.sub a1))).mul
          (rp g hg.1.le (continuous_const.sub b1))))
  obtain ⟨⟨⟨a₁, a₂⟩, ⟨b₁, b₂⟩⟩, ⟨ha₂0, ha21, ha₁1, hb₂0, hb21, hb₁1⟩, hmax⟩ := hKc.exists_isMaxOn
    ⟨((2 / 3, 1 / 3), (2 / 3, 1 / 3)), by simp only [K, mem_ofPred]; norm_num⟩ hcont
  have hle : ∀ u₁ u₂ v₁ v₂, 0 ≤ u₂ → u₂ ≤ u₁ → u₁ ≤ 1 → 0 ≤ v₂ → v₂ ≤ v₁ → v₁ ≤ 1 →
      zh g d u₁ u₂ v₁ v₂ ≤ zh g d a₁ a₂ b₁ b₂ :=
    fun u₁ u₂ v₁ v₂ h1 h2 h3 h4 h5 h6 => @hmax ((u₁, u₂), (v₁, v₂)) ⟨h1, h2, h3, h4, h5, h6⟩
  have hbeat : ∀ {g' d' m₁ m₂ n₁ : ℝ}, g' ∈ Ioo 0 1 → d' ∈ Ioo 0 1 → vc g' d' m₁ m₂ n₁ →
      ∃ v₂ ∈ Ioo 0 n₁, qr g' d' m₁ m₂ n₁ < zh g' d' m₁ m₂ n₁ v₂ := by
    rintro g' d' m₁ m₂ n₁ hg' hd' ⟨hm₂, hm21, hm₁, hn₁, _, _, _⟩
    let G (τ : ℝ) : ℝ :=
      (1 - m₁) ^ d' * (1 - n₁ * τ) ^ g' + ((1 - m₂) ^ d' - (1 - m₁) ^ d') * (1 - n₁) ^ g'
    have hG0 : G 0 = qu g' d' m₁ m₂ n₁ := by simp [G, qu]
    obtain ⟨τ, hτ, hgt⟩ := qby hg' (zas hd'.1 hm₂ hm21.le hn₁.1.le)
      (mul_pos (sub_pos.mpr (rpow_lt_one (hm₂.trans hm21).le hm₁ hd'.1))
        (rpow_pos_of_pos hn₁.1 g')) (hG0 ▸ wr hd'.1 hm21.le hm₁ hn₁.2.le)
      (((zdx g' n₁).const_mul ((1 - m₁) ^ d')).add_const _)
    refine ⟨n₁ * τ, ⟨mul_pos hn₁.1 hτ.1, mul_lt_of_lt_one_right hn₁.1 hτ.2⟩, ?_⟩
    have : zh g' d' m₁ m₂ n₁ (n₁ * τ) =
        (qw g' d' m₁ m₂ n₁ + (1 - m₁ ^ d') * n₁ ^ g' * τ ^ g') * G τ := by
      unfold zh ze zf qw; dsimp only [G]; rw [mul_rpow hn₁.1.le hτ.1.le]; ring
    rw [this]; exact (show qr g' d' m₁ m₂ n₁ = qw g' d' m₁ m₂ n₁ * G 0 by
      rw [hG0]; rfl) ▸ hgt
  have hside : ∀ {g' d' u₁ u₂ v₁ v₂ p₁' p₂' q₁' : ℝ}, g' ∈ Ioo 0 1 → d' ∈ Ioo 0 1 →
      vc g' d' p₁' p₂' q₁' →
      (∀ x₁ x₂ y₁, 0 ≤ x₂ → x₂ ≤ x₁ → x₁ ≤ 1 → y₁ ∈ Icc 0 1 →
        qr g' d' x₁ x₂ y₁ ≤ qr g' d' p₁' p₂' q₁') →
      0 ≤ u₂ → u₂ ≤ u₁ → u₁ ≤ 1 → 0 ≤ v₂ → v₂ ≤ v₁ → v₁ ≤ 1 →
      (∀ x₁ x₂ y₁ y₂, 0 ≤ x₂ → x₂ ≤ x₁ → x₁ ≤ 1 → 0 ≤ y₂ → y₂ ≤ y₁ → y₁ ≤ 1 →
        zh g' d' x₁ x₂ y₁ y₂ ≤ zh g' d' u₁ u₂ v₁ v₂) →
      qr g' d' p₁' p₂' q₁' < zh g' d' u₁ u₂ v₁ v₂ ∧ 0 < v₂ ∧ u₂ < u₁ ∧ u₁ < 1 := by
    intro g' d' u₁ u₂ v₁ v₂ p₁' p₂' q₁' hg' hd' hs hm u20 u21 u11 v20 v21 v11 hM
    obtain ⟨w, hw, hlt⟩ := hbeat hg' hd' hs
    have hgt := hlt.trans_le (hM _ _ _ _ hs.1.le hs.2.1.le hs.2.2.1.le hw.1.le hw.2.le
      hs.2.2.2.1.2.le)
    refine ⟨hgt, lt_of_le_of_ne v20 fun h => ?_, lt_of_le_of_ne u21 fun h => ?_,
      lt_of_le_of_ne u11 fun h => ?_⟩
    · have : zh g' d' u₁ u₂ v₁ 0 = qr g' d' u₁ u₂ v₁ := by
        unfold zh ze zf qr qw qu; simp [zero_rpow hg'.1.ne']
      linarith [h ▸ this, hm u₁ u₂ v₁ u20 u21 u11 ⟨v20.trans v21, v11⟩]
    · subst h; have : zh g' d' u₂ u₂ v₁ v₂ = qr g' d' 1 u₂ v₂ := by
        unfold zh ze zf qr qw qu; simp [zero_rpow hd'.1.ne']
      linarith [hm 1 u₂ v₂ u20 u11 le_rfl ⟨v20, v21.trans v11⟩]
    · subst h; have : zh g' d' 1 u₂ v₁ v₂ = qr g' d' 1 u₂ v₁ := by
        unfold zh ze zf qr qw qu; simp [zero_rpow hd'.1.ne']
      linarith [hm 1 u₂ v₁ u20 u21 le_rfl ⟨v20.trans v21, v11⟩]
  rcases hside hg hd hp_s hp_m ha₂0 ha21 ha₁1 hb₂0 hb21 hb₁1 hle with ⟨hgt_gd, hb₂, ha21', ha₁⟩
  rcases hside hd hg hr_s hr_m hb₂0 hb21 hb₁1 ha₂0 ha21 ha₁1 (fun x₁ x₂ y₁ y₂ h1 h2 h3 h4 h5 h6 =>
    by
    rw [wp d g, wp d g]; exact hle y₁ y₂ x₁ x₂ h4 h5 h6 h1 h2 h3)
    with ⟨_, ha₂, hb21', hb₁⟩
  have hpair : ∀ {g' d' u₁ u₂ v₁ v₂ : ℝ}, g' ∈ Ioo 0 1 → d' ∈ Ioo 0 1 →
      0 < u₂ → u₂ < u₁ → u₁ < 1 → 0 < v₂ → v₂ < v₁ → v₁ < 1 →
      (∀ w₁ w₂, 0 ≤ w₂ → w₂ ≤ w₁ → w₁ ≤ 1 → zh g' d' w₁ w₂ v₁ v₂ ≤ zh g' d' u₁ u₂ v₁ v₂) →
      (1 - d') * ql (1 - u₁) = log (ze g' d' u₁ u₂ v₁ v₂ /
        zf g' d' u₁ u₂ v₁ v₂) + xm g' (ql (1 - v₁)) (ql (1 - v₂)) ∧
      (1 - d') * ql (1 - u₂) = log (ze g' d' u₁ u₂ v₁ v₂ /
        zf g' d' u₁ u₂ v₁ v₂) + zz g' (ql (1 - v₁)) := by
    intro g' d' u₁ u₂ v₁ v₂ hg' hd' hu₂ hu21 hu₁ hv₂ hv21 hv₁ hM
    have hNp := zbm (g := g') hd'.1 hu₂ hu21 hu₁ hv₂ hv21
    have hDp := qck (g := g') hd'.1 hu21 hu₁ hv21 hv₁
    have h1v₁ : 1 - v₁ ∈ Ioo 0 1 := ⟨sub_pos.mpr hv₁, sub_lt_self 1 (hv₂.trans hv21)⟩
    refine ⟨?_, ?_⟩
    · have h := ko (c₀ := u₂ ^ d' * (1 - v₁ ^ g') + v₂ ^ g')
        (d₀ := (1 - u₂) ^ d' * (1 - v₁) ^ g') ⟨hu₂.trans hu21, hu₁⟩ hd'
        (sub_pos.mpr (rpow_lt_rpow hv₂.le hv21 hg'.1))
        (sub_pos.mpr (rpow_lt_rpow h1v₁.1.le (sub_lt_sub_left hv21 1) hg'.1)) hNp hDp
        (by unfold ze; ring) (by unfold zf; ring)
        (by filter_upwards [Ioo_mem_nhds hu21 hu₁] with w hw
            have e : ∀ z, (u₂ ^ d' * (1 - v₁ ^ g') + v₂ ^ g' + z ^ d' * (v₁ ^ g' - v₂ ^ g')) *
              ((1 - u₂) ^ d' * (1 - v₁) ^ g' + (1 - z) ^ d' * ((1 - v₂) ^ g' - (1 - v₁) ^ g')) =
              zh g' d' z u₂ v₁ v₂ := fun _ => by unfold zh ze zf; ring
            rw [e, e]; exact hM w u₂ hu₂.le hw.1.le hw.2.le)
      unfold xm; rwa [zj h1v₁,
        zj ⟨sub_pos.mpr (hv21.trans hv₁), sub_lt_self 1 hv₂⟩,
        sub_sub_cancel, sub_sub_cancel]
    · have h := ko (c₀ := u₁ ^ d' * v₁ ^ g' + (1 - u₁ ^ d') * v₂ ^ g')
        (d₀ := (1 - u₁) ^ d' * ((1 - v₂) ^ g' - (1 - v₁) ^ g')) ⟨hu₂, hu21.trans hu₁⟩ hd'
        (sub_pos.mpr (rpow_lt_one (hv₂.trans hv21).le hv₁ hg'.1))
        (rpow_pos_of_pos h1v₁.1 g') hNp hDp
        (by unfold ze; ring) (by unfold zf; ring)
        (by filter_upwards [Ioo_mem_nhds hu₂ hu21] with w hw
            have e : ∀ z, (u₁ ^ d' * v₁ ^ g' + (1 - u₁ ^ d') * v₂ ^ g' + z ^ d' * (1 - v₁ ^ g')) *
              ((1 - u₁) ^ d' * ((1 - v₂) ^ g' - (1 - v₁) ^ g') + (1 - z) ^ d' * (1 - v₁) ^ g') =
              zh g' d' u₁ z v₁ v₂ := fun _ => by unfold zh ze zf; ring
            rw [e, e]; exact hM u₁ w hw.1.le hw.2.le hu₁.le)
      unfold zz; rwa [zj h1v₁, sub_sub_cancel]
  rcases hpair hg hd ha₂ ha21' ha₁ hb₂ hb21' hb₁
    (fun w₁ w₂ h1 h2 h3 => hle w₁ w₂ b₁ b₂ h1 h2 h3 hb₂0 hb21 hb₁1) with ⟨ev1, ev2⟩
  rcases hpair hd hg hb₂ hb21' hb₁ ha₂ ha21' ha₁
    (fun w₁ w₂ h1 h2 h3 => by
      rw [wp d g, wp d g]; exact hle a₁ a₂ w₁ w₂ ha₂0 ha21 ha₁1 h1 h2 h3)
    with ⟨eu1, eu2⟩
  rw [show ze d g b₁ b₂ a₁ a₂ = ze g d a₁ a₂ b₁ b₂ by unfold ze; ring,
      show zf d g b₁ b₂ a₁ a₂ = zf g d a₁ a₂ b₁ b₂ by unfold zf; ring] at eu1 eu2
  rcases zgb hg hd hstat ⟨ha₂, ha21', ha₁, hb₂, hb21', hb₁, ev1, ev2, eu1, eu2⟩
    with ⟨rfl, rfl, rfl, rfl⟩
  exact (hp_g x y hx hy).trans hgt_gd

end ContractionAndPotentials

/-! ## Variational KKT reduction, Conjecture 2, four-atom rigidity, and 3D Ingleton region -/

section HalfTableKKTAndConjectureTwo

open Filter Real Set
open Finset hiding Icc Ico Ioc Ioo Ici Ioi mem_univ

private def qn {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) : Prop :=
  (∀ a i j, 0 ≤ P a i j) ∧ ∀ a : Fin 2, (∑ i : Fin M, ∑ j : Fin N, P a i j) = 1 / 2

private def qb {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (i : Fin M) (j : Fin N) : ℝ :=
  P 0 i j + P 1 i j

private def qa {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (a : Fin 2) (i : Fin M) : ℝ :=
  ∑ j : Fin N, P a i j

private def qf {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (a : Fin 2) (j : Fin N) : ℝ :=
  ∑ i : Fin M, P a i j

private def qg {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (i : Fin M) : ℝ :=
  ∑ j : Fin N, qb P i j

private def qk {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (j : Fin N) : ℝ :=
  ∑ i : Fin M, qb P i j

private noncomputable def qe {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (i : Fin M) : ℝ :=
  qa P 1 i / qg P i

private noncomputable def qh {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (j : Fin N) : ℝ :=
  qf P 1 j / qk P j

private noncomputable def qc {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) : ℝ :=
  ∑ i : Fin M, (entropyTerm (qa P 0 i) + entropyTerm (qa P 1 i) - entropyTerm (qg P i))

private noncomputable def qd {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) : ℝ :=
  ∑ j : Fin N, (entropyTerm (qf P 0 j) + entropyTerm (qf P 1 j) - entropyTerm (qk P j))

private noncomputable def qm {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) : ℝ :=
  mutualInfo (fun ij : Fin M × Fin N => qb P ij.1 ij.2)

private noncomputable def qp {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) : ℝ :=
  qm P - halfEnvelopeSurface (qc P) (qd P)

private def qo {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) : Fin 2 → Fin N → Fin M → ℝ :=
  fun a j i => P a i j

private def zq {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) : Fin 2 → Fin M → Fin N → ℝ :=
  fun a i j => P (1 - a) i j

private def zg {M₁ N₁ M₂ N₂ : ℕ} (er : Fin M₁ ≃ Fin M₂) (ec : Fin N₁ ≃ Fin N₂)
    (P : Fin 2 → Fin M₂ → Fin N₂ → ℝ) : Fin 2 → Fin M₁ → Fin N₁ → ℝ :=
  fun a i j => P a (er i) (ec j)

private lemma zl {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (i : Fin M) :
    qg P i = qa P 0 i + qa P 1 i := by
  simp only [qg, qb, qa, sum_add_distrib]

private lemma zn {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (j : Fin N) :
    qk P j = qf P 0 j + qf P 1 j := by
  simp only [qk, qb, qf, sum_add_distrib]

private lemma xr {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P)
    (i : Fin M) (j : Fin N) : 0 ≤ qb P i j :=
  add_nonneg (hP.1 0 i j) (hP.1 1 i j)

private lemma xc {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P)
    (a : Fin 2) (i : Fin M) : 0 ≤ qa P a i :=
  sum_nonneg fun j _ => hP.1 a i j

private lemma xg {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P)
    (a : Fin 2) (j : Fin N) : 0 ≤ qf P a j :=
  sum_nonneg fun i _ => hP.1 a i j

private lemma xj {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P)
    (i : Fin M) : 0 ≤ qg P i :=
  sum_nonneg fun j _ => xr hP i j

private lemma kd {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P)
    (j : Fin N) : 0 ≤ qk P j :=
  sum_nonneg fun i _ => xr hP i j

private lemma vb {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P) :
    (∑ i : Fin M, qg P i) = 1 := by
  simp_rw [zl, sum_add_distrib, qa, hP.2 0, hP.2 1]; norm_num

private lemma ws {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P) :
    IsJointPMF (fun ij : Fin M × Fin N => qb P ij.1 ij.2) :=
  ⟨fun ij => xr hP ij.1 ij.2, by rw [Fintype.sum_prod_type]; exact vb hP⟩

private lemma kq {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P) :
    0 < M ∧ 0 < N := by
  have hM : 0 < M := Nat.pos_of_ne_zero fun h0 => by
    subst h0; have := hP.2 0; simp at this
  have hN : 0 < N := Nat.pos_of_ne_zero fun h0 => by
    subst h0; have := hP.2 0; simp at this
  exact ⟨hM, hN⟩

private lemma xf {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P)
    (i : Fin M) : qe P i ∈ Icc 0 1 := by
  unfold qe; rcases eq_or_lt_of_le (xj hP i) with h0 | hp
  · simp [← h0]
  · exact ⟨div_nonneg (xc hP 1 i) hp.le,
      (div_le_one hp).mpr (by rw [zl]; linarith [xc hP 0 i])⟩

private lemma jj {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P)
    (j : Fin N) : qh P j ∈ Icc 0 1 := by
  unfold qh; rcases eq_or_lt_of_le (kd hP j) with h0 | hp
  · simp [← h0]
  · exact ⟨div_nonneg (xg hP 1 j) hp.le,
      (div_le_one hp).mpr (by rw [zn]; linarith [xg hP 0 j])⟩

private lemma je {a₀ a₁ : ℝ} (h0 : 0 ≤ a₀) (h1 : 0 ≤ a₁) :
    (a₀ + a₁) * binaryEntropy (a₁ / (a₀ + a₁)) =
      entropyTerm a₀ + entropyTerm a₁ - entropyTerm (a₀ + a₁) := by
  rcases eq_or_lt_of_le (add_nonneg h0 h1) with hs | hsp
  · have ha0 : a₀ = 0 := by linarith
    have ha1 : a₁ = 0 := by linarith
    simp [ha0, ha1, qt]
  · have hne : a₀ + a₁ ≠ 0 := ne_of_gt hsp
    have hsub : 1 - a₁ / (a₀ + a₁) = a₀ / (a₀ + a₁) := by field_simp; ring
    have he0 : a₀ = (a₀ + a₁) * (a₀ / (a₀ + a₁)) := (mul_div_cancel₀ a₀ hne).symm
    have he1 : a₁ = (a₀ + a₁) * (a₁ / (a₀ + a₁)) := (mul_div_cancel₀ a₁ hne).symm
    have m0 := zy hsp.le (div_nonneg h0 hsp.le)
    have m1 := zy hsp.le (div_nonneg h1 hsp.le); rw [← he0] at m0; rw [← he1] at m1
    unfold binaryEntropy; rw [hsub, m0, m1]
    have hq : (a₀ / (a₀ + a₁) + a₁ / (a₀ + a₁)) * entropyTerm (a₀ + a₁) =
        entropyTerm (a₀ + a₁) := by rw [← add_div, div_self hne, one_mul]
    linarith

private lemma kh {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P) :
    qc P = ∑ i : Fin M, qg P i * binaryEntropy (qe P i) := by
  unfold qc qe
  refine sum_congr rfl fun i _ => ?_
  rw [zl, je (xc hP 0 i) (xc hP 1 i)]

private lemma zv {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hP : qn P) : qn (qo P) :=
  ⟨fun a j i => hP.1 a i j, fun a => by unfold qo; rw [sum_comm]; exact hP.2 a⟩

private lemma xy {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) :
    qc (qo P) = qd P ∧ qd (qo P) = qc P ∧
    qm (qo P) = qm P ∧ qp (qo P) = qp P := by
  have h1 : qc (qo P) = qd P := rfl; have h2 : qd (qo P) = qc P := rfl
  have h3 : qm (qo P) = qm P := by
    unfold qm mutualInfo shannonEntropy qo qb
    have hs : (∑ ij : Fin N × Fin M, entropyTerm (P 0 ij.2 ij.1 + P 1 ij.2 ij.1)) =
        ∑ ij : Fin M × Fin N, entropyTerm (P 0 ij.1 ij.2 + P 1 ij.1 ij.2) := by
      rw [Fintype.sum_prod_type, Fintype.sum_prod_type, sum_comm]
    rw [hs]; ring
  exact ⟨h1, h2, h3, by unfold qp; rw [h1, h2, h3, vu]⟩

private lemma wj {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P) :
    qc P ∈ Icc 0 (log 2) := by
  rw [kh hP]
  refine ⟨sum_nonneg fun i _ => mul_nonneg (xj hP i)
    (zeu (xf hP i).1 (xf hP i).2), ?_⟩
  calc ∑ i : Fin M, qg P i * binaryEntropy (qe P i)
      ≤ ∑ i : Fin M, qg P i * log 2 := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
          (zgo (xf hP i).1 (xf hP i).2) (xj hP i)
    _ = log 2 := by rw [← sum_mul, vb hP, one_mul]

private lemma vz {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P) :
    qd P ∈ Icc 0 (log 2) := by
  have heq : qd P = qc (qo P) := rfl
  rw [heq]; exact wj (zv hP)

private lemma zep {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hP : qn P) : qn (zq P) :=
  ⟨fun a i j => hP.1 (1 - a) i j, fun a => hP.2 (1 - a)⟩

private lemma zbh {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) :
    qc (zq P) = qc P ∧ qd (zq P) = qd P ∧
    qm (zq P) = qm P ∧ qp (zq P) = qp P := by
  have hc : ∀ i j, qb (zq P) i j = qb P i j := fun i j => add_comm _ _
  have h1 : qc (zq P) = qc P := sum_congr rfl fun i _ => by
      simp only [qg, hc, qa, zq, show (1 : Fin 2) - 0 = 1 from rfl,
        show (1 : Fin 2) - 1 = 0 from rfl]; ring
  have h2 : qd (zq P) = qd P := sum_congr rfl fun j _ => by
      simp only [qk, hc, qf, zq, show (1 : Fin 2) - 0 = 1 from rfl,
        show (1 : Fin 2) - 1 = 0 from rfl]; ring
  have h3 : qm (zq P) = qm P := by simp only [qm, hc]
  exact ⟨h1, h2, h3, by simp only [qp, h1, h2, h3]⟩

private lemma kr {M₁ N₁ M₂ N₂ : ℕ} (er : Fin M₁ ≃ Fin M₂) (ec : Fin N₁ ≃ Fin N₂)
    {P : Fin 2 → Fin M₂ → Fin N₂ → ℝ} (hP : qn P) : qn (zg er ec P) := by
  refine ⟨fun a i j => hP.1 a (er i) (ec j), fun a => ?_⟩
  unfold zg
  refine (Fintype.sum_equiv er _ (fun i => ∑ j, P a i j) fun i =>
    Fintype.sum_equiv ec (fun j => P a (er i) (ec j)) (fun j => P a (er i) j) fun _ => rfl).trans
    (hP.2 a)

private lemma kn {M₁ N₁ M₂ N₂ : ℕ} (er : Fin M₁ ≃ Fin M₂) (ec : Fin N₁ ≃ Fin N₂)
    (P : Fin 2 → Fin M₂ → Fin N₂ → ℝ) :
    qc (zg er ec P) = qc P ∧ qd (zg er ec P) = qd P ∧
    qm (zg er ec P) = qm P ∧ qp (zg er ec P) = qp P := by
  have hra : ∀ a i, qa (zg er ec P) a i = qa P a (er i) :=
    fun a i => Fintype.sum_equiv ec _ _ (fun _ => rfl)
  have hca : ∀ a j, qf (zg er ec P) a j = qf P a (ec j) :=
    fun a j => Fintype.sum_equiv er _ _ (fun _ => rfl)
  have hr : ∀ i, qg (zg er ec P) i = qg P (er i) :=
    fun i => Fintype.sum_equiv ec _ _ (fun _ => rfl)
  have hc : ∀ j, qk (zg er ec P) j = qk P (ec j) :=
    fun j => Fintype.sum_equiv er _ _ (fun _ => rfl)
  have h1 : qc (zg er ec P) = qc P := by
    unfold qc; simp_rw [hra, hr]; exact Fintype.sum_equiv er _ _ (fun _ => rfl)
  have h2 : qd (zg er ec P) = qd P := by
    unfold qd; simp_rw [hca, hc]; exact Fintype.sum_equiv ec _ _ (fun _ => rfl)
  have h3 : qm (zg er ec P) = qm P := by
    unfold qm mutualInfo shannonEntropy
    have s1 : (∑ i : Fin M₁, entropyTerm (qg (zg er ec P) i)) =
        ∑ i : Fin M₂, entropyTerm (qg P i) := by
      simp_rw [hr]; exact Fintype.sum_equiv er _ _ (fun _ => rfl)
    have s2 : (∑ j : Fin N₁, entropyTerm (qk (zg er ec P) j)) =
        ∑ j : Fin N₂, entropyTerm (qk P j) := by
      simp_rw [hc]; exact Fintype.sum_equiv ec _ _ (fun _ => rfl)
    have s3 : (∑ ij : Fin M₁ × Fin N₁, entropyTerm (qb (zg er ec P) ij.1 ij.2)) =
        ∑ ij : Fin M₂ × Fin N₂, entropyTerm (qb P ij.1 ij.2) :=
      Fintype.sum_equiv (er.prodCongr ec) _ _ (fun _ => rfl)
    exact congrArg₂ (· - ·) (congrArg₂ (· + ·) s1 s2) s3
  exact ⟨h1, h2, h3, by simp only [qp, h1, h2, h3]⟩

private lemma zfs {γ δ : Type*} [Fintype γ] [Fintype δ]
    {P : Fin 2 × Fin 2 × γ × δ → ℝ} (hP : IsJointPMF P) (hM : HasBaseMarginal halfErasurePMF P)
    (a : Fin 2) (c : γ) (d : δ) : P (a, a, c, d) = 0 := by
  have hs := hM (a, a); rcases vy with ⟨h00, _, _, h11⟩
  have hza : halfErasurePMF (a, a) = 0 := by fin_cases a <;> assumption
  rw [hza] at hs
  exact (sum_eq_zero_iff_of_nonneg fun cd _ => hP.1 (a, a, cd.1, cd.2)).mp hs
    (c, d) (Finset.mem_univ (c, d))

private lemma qfe {α β : Type*} [Fintype α] [Fintype β] (e : α ≃ β) (g : β → ℝ) :
    (∑ a, g (e a)) = ∑ b, g b :=
  Fintype.sum_equiv e (fun a => g (e a)) g fun _ => rfl

private lemma qcm {Γ Δ : Type*} [Fintype Γ] [Fintype Δ] {K L : ℕ} (eG : Fin K ≃ Γ) (eD : Fin L ≃ Δ)
    (F : Fin 2 × Fin 2 × Γ × Δ → ℝ) (hF : ∀ ω, 0 ≤ F ω)
    (hFM : ∀ ab, (∑ g, ∑ d, F (ab.1, ab.2, g, d)) = halfErasurePMF ab)
    (hr : ∀ a i, (∑ b, ∑ d, F (a, b, eG i, d)) = ∑ j, F (a, 1 - a, eG i, eD j))
    (hc : ∀ i j, (∑ a, ∑ b, F (a, b, eG i, eD j)) =
      F (0, 1, eG i, eD j) + F (1, 0, eG i, eD j)) :
    condMutualInfo (fun abg : Fin 2 × Fin 2 × Γ => ∑ d, F (abg.1, abg.2.1, abg.2.2, d)) =
      qc (fun a i j => F (a, 1 - a, eG i, eD j)) := by
  rw [kz (T := fun abg : Fin 2 × Fin 2 × Γ => ∑ d, F (abg.1, abg.2.1, abg.2.2, d))
    (fun _ => sum_nonneg fun _ _ => hF _)
    (by rw [show (fun ab => ∑ g, ∑ d, F (ab.1, ab.2, g, d)) = halfErasurePMF from funext hFM]
        exact vh)]
  unfold shannonEntropy qc
  rw [Fintype.sum_prod_type, sum_comm,
    ← qfe eG (fun g => ∑ a, entropyTerm (∑ b, ∑ d, F (a, b, g, d))),
    ← qfe eG (fun g => entropyTerm (∑ ab : Fin 2 × Fin 2, ∑ d, F (ab.1, ab.2, g, d))),
    ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  have h2 : (∑ ab : Fin 2 × Fin 2, ∑ d, F (ab.1, ab.2, eG i, d)) =
      ∑ j, (F (0, 1, eG i, eD j) + F (1, 0, eG i, eD j)) := by
    rw [sum_comm, ← qfe eD (fun d => ∑ ab : Fin 2 × Fin 2, F (ab.1, ab.2, eG i, d))]
    exact sum_congr rfl fun j _ =>
      (Fintype.sum_prod_type fun ab : Fin 2 × Fin 2 => F (ab.1, ab.2, eG i, eD j)).trans (hc i j)
  rw [Fin.sum_univ_two, hr 0 i, hr 1 i, h2]; unfold qa qg qb; rfl

private lemma wa {γ δ : Type*} [Fintype γ] [Fintype δ] {M N : ℕ}
    (eγ : Fin M ≃ γ) (eδ : Fin N ≃ δ) {P : Fin 2 × Fin 2 × γ × δ → ℝ}
    (hP : IsJointPMF P) (hM : HasBaseMarginal halfErasurePMF P) :
    let T : Fin 2 → Fin M → Fin N → ℝ := fun a i j => P (a, 1 - a, eγ i, eδ j)
    qn T ∧ ingletonTriple P = (qc T, qd T, qm T) ∧
      (∀ i j, (∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, eγ i, eδ j)) = qb T i j) ∧
      (∀ a i, (∑ bd : Fin 2 × δ, P (a, bd.1, eγ i, bd.2)) = qa T a i) ∧
      (∀ a j, (∑ bc : Fin 2 × γ, P (a, bc.1, bc.2, eδ j)) = qf T a j) := by
  intro T
  have h00 := zfs (P := P) hP hM 0; have h11 := zfs (P := P) hP hM 1
  have hbs : ∀ a c d, (∑ b, P (a, b, c, d)) = P (a, 1 - a, c, d) := fun a c d => by
    fin_cases a
    · change (∑ b, P (0, b, c, d)) = P (0, 1, c, d); rw [Fin.sum_univ_two, h00, zero_add]
    · change (∑ b, P (1, b, c, d)) = P (1, 0, c, d); rw [Fin.sum_univ_two, h11, add_zero]
  have hab2 : ∀ i j, (∑ a, ∑ b, P (a, b, eγ i, eδ j)) = qb T i j := fun i j => by
    simp_rw [hbs]; rw [Fin.sum_univ_two]; rfl
  have hab : ∀ i j, (∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, eγ i, eδ j)) = qb T i j := fun i j =>
    (Fintype.sum_prod_type fun ab : Fin 2 × Fin 2 => P (ab.1, ab.2, eγ i, eδ j)).trans (hab2 i j)
  have hra2 : ∀ a i, (∑ b, ∑ d, P (a, b, eγ i, d)) = qa T a i := fun a i => by
    rw [sum_comm]; simp_rw [hbs]; exact (qfe eδ (fun d => P (a, 1 - a, eγ i, d))).symm
  have hra : ∀ a i, (∑ bd : Fin 2 × δ, P (a, bd.1, eγ i, bd.2)) = qa T a i := fun a i =>
    (Fintype.sum_prod_type fun bd : Fin 2 × δ => P (a, bd.1, eγ i, bd.2)).trans (hra2 a i)
  have hca2 : ∀ a j, (∑ b, ∑ c, P (a, b, c, eδ j)) = qf T a j := fun a j => by
    rw [sum_comm]; simp_rw [hbs]; exact (qfe eγ (fun c => P (a, 1 - a, c, eδ j))).symm
  have hca : ∀ a j, (∑ bc : Fin 2 × γ, P (a, bc.1, bc.2, eδ j)) = qf T a j := fun a j =>
    (Fintype.sum_prod_type fun bc : Fin 2 × γ => P (a, bc.1, bc.2, eδ j)).trans (hca2 a j)
  have hM' : ∀ ab : Fin 2 × Fin 2, (∑ c, ∑ d, P (ab.1, ab.2, c, d)) = halfErasurePMF ab :=
    fun ab => (Fintype.sum_prod_type fun cd : γ × δ => P (ab.1, ab.2, cd.1, cd.2)).symm.trans
      (hM ab)
  have hT : qn T := ⟨fun _ _ _ => hP.1 _, fun a => by
    rcases vy with ⟨_, h10, h01, _⟩
    have hs : (∑ i, ∑ j, T a i j) = halfErasurePMF (a, 1 - a) := by
      simp_rw [show ∀ i, (∑ j, T a i j) = ∑ d, P (a, 1 - a, eγ i, d) from fun i =>
        qfe eδ (fun d => P (a, 1 - a, eγ i, d))]
      rw [qfe eγ (fun c => ∑ d, P (a, 1 - a, c, d)), hM' (a, 1 - a)]
    rw [hs]; fin_cases a <;> [exact h01; exact h10]⟩
  have hcd : qc (fun a j i => P (a, 1 - a, eγ i, eδ j)) = qd T := by
    unfold qc qd qa qf qg qk qb; rfl
  refine ⟨hT, Prod.ext (qcm eγ eδ P hP.1 hM' hra2 hab2)
    (Prod.ext ((qcm eδ eγ (fun q => P (q.1, q.2.1, q.2.2.2, q.2.2.1)) (fun _ => hP.1 _)
      (fun ab => sum_comm.trans (hM' ab)) hca2 fun j i => hab2 i j).trans hcd) ?_),
    hab, hra, hca⟩
  dsimp only [ingletonTriple]; unfold qm mutualInfo shannonEntropy
  have ec : ∀ i, (∑ d, ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, eγ i, d)) = ∑ j, qb T i j :=
    fun i => (qfe eδ (fun d => ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, eγ i, d))).symm.trans
      (sum_congr rfl fun j _ => hab i j)
  have ed : ∀ j, (∑ c, ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, eδ j)) = ∑ i, qb T i j :=
    fun j => (qfe eγ (fun c => ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, eδ j))).symm.trans
      (sum_congr rfl fun i _ => hab i j)
  have e1 : (∑ c, entropyTerm (∑ d, ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, d))) =
      ∑ i, entropyTerm (qg T i) := by
    rw [← qfe eγ (fun c => entropyTerm (∑ d, ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, d)))]
    exact sum_congr rfl fun i _ => congrArg entropyTerm (ec i)
  have e2 : (∑ d, entropyTerm (∑ c, ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, d))) =
      ∑ j, entropyTerm (qk T j) := by
    rw [← qfe eδ (fun d => entropyTerm (∑ c, ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, d)))]
    exact sum_congr rfl fun j _ => congrArg entropyTerm (ed j)
  have e3 : (∑ cd : γ × δ, entropyTerm (∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, cd.1, cd.2))) =
      ∑ ij : Fin M × Fin N, entropyTerm (qb T ij.1 ij.2) := by
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type,
      ← qfe eγ (fun c => ∑ d, entropyTerm (∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, d)))]
    refine sum_congr rfl fun i _ => ?_
    rw [← qfe eδ (fun d => entropyTerm (∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, eγ i, d)))]
    exact sum_congr rfl fun j _ => congrArg entropyTerm (hab i j)
  rw [e1, e2, e3]; rfl

private def zd {M N : ℕ} (i₀ : Fin (M + 1)) (P : Fin 2 → Fin (M + 1) → Fin N → ℝ) :
    Fin 2 → Fin M → Fin N → ℝ :=
  fun a i j => P a (i₀.succAbove i) j

private lemma vx {M N : ℕ} {i₀ : Fin (M + 1)} {P : Fin 2 → Fin (M + 1) → Fin N → ℝ}
    (hP : qn P) (hz : qg P i₀ = 0) :
    qn (zd i₀ P) ∧ qc (zd i₀ P) = qc P ∧
      qd (zd i₀ P) = qd P ∧ qm (zd i₀ P) = qm P ∧
      qp (zd i₀ P) = qp P ∧
      (∀ j, qk (zd i₀ P) j = qk P j) ∧
      (∀ j, qh (zd i₀ P) j = qh P j) := by
  have hcell0 : ∀ j, qb P i₀ j = 0 := fun j =>
    (sum_eq_zero_iff_of_nonneg fun j' _ => xr hP i₀ j').mp hz j (Finset.mem_univ j)
  have hP0 : ∀ a j, P a i₀ j = 0 := fun a j => by
    have := hcell0 j; unfold qb at this
    fin_cases a <;> (simp only [Fin.zero_eta, Fin.mk_one] at *; linarith [hP.1 0 i₀ j, hP.1 1 i₀ j])
  have hra0 : ∀ a, qa P a i₀ = 0 := fun a => sum_eq_zero fun j _ => hP0 a j
  have hcolA : ∀ a j, qf (zd i₀ P) a j = qf P a j := fun a j => by
    unfold qf zd; rw [Fin.sum_univ_succAbove _ i₀, hP0 a j, zero_add]
  have hcol : ∀ j, qk (zd i₀ P) j = qk P j := fun j => by
    rw [zn, zn, hcolA 0 j, hcolA 1 j]
  have hQ : qn (zd i₀ P) := ⟨fun a i j => hP.1 a _ j, fun a => by
    have := hP.2 a
    rw [Fin.sum_univ_succAbove _ i₀, show (∑ j, P a i₀ j) = 0 from hra0 a, zero_add] at this
    exact this⟩
  have hHc : qc (zd i₀ P) = qc P := by
    unfold qc
    rw [Fin.sum_univ_succAbove (fun i => entropyTerm (qa P 0 i) +
        entropyTerm (qa P 1 i) - entropyTerm (qg P i)) i₀,
      hra0 0, hra0 1, hz, qt, add_zero, sub_self, zero_add]
    rfl
  have hHd : qd (zd i₀ P) = qd P := by unfold qd; simp_rw [hcolA, hcol]
  have hMI : qm (zd i₀ P) = qm P := by
    unfold qm mutualInfo shannonEntropy
    have s1 : (∑ i : Fin (M + 1), entropyTerm (qg P i)) =
        ∑ i : Fin M, entropyTerm (qg (zd i₀ P) i) := by
      rw [Fin.sum_univ_succAbove _ i₀, hz, qt, zero_add]; rfl
    have s2 : (∑ j : Fin N, entropyTerm (qk (zd i₀ P) j)) =
        ∑ j : Fin N, entropyTerm (qk P j) := by simp_rw [hcol]
    have s3 : (∑ ij : Fin (M + 1) × Fin N, entropyTerm (qb P ij.1 ij.2)) =
        ∑ ij : Fin M × Fin N, entropyTerm (qb (zd i₀ P) ij.1 ij.2) := by
      rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Fin.sum_univ_succAbove _ i₀,
        show (∑ j, entropyTerm (qb P i₀ j)) = 0 from
          sum_eq_zero fun j _ => by rw [hcell0 j, qt], zero_add]; rfl
    exact congrArg₂ (· - ·) (congrArg₂ (· + ·) s1.symm s2) s3.symm
  exact ⟨hQ, hHc, hHd, hMI, by simp only [qp, hHc, hHd, hMI], hcol,
    fun j => by simp only [qh, hcolA, hcol]⟩

private lemma zdi {M N : ℕ} {P : Fin 2 → Fin (M + 1) → Fin N → ℝ}
    (hP : qn P) {i₁ i₂ : Fin (M + 1)} (hne : i₁ ≠ i₂)
    (hu₁ : 0 < qg P i₁) (hu₂ : 0 < qg P i₂) (hpost : qe P i₁ = qe P i₂) :
    ∃ Q : Fin 2 → Fin M → Fin N → ℝ,
      qn Q ∧ qc Q = qc P ∧ qd Q = qd P ∧ qm Q ≤ qm P ∧ qp Q ≤ qp P := by
  obtain ⟨k₁, hk₁⟩ := Fin.exists_succAbove_eq hne
  let Q (a : Fin 2) (k : Fin M) (j : Fin N) : ℝ :=
    if k = k₁ then P a i₁ j + P a i₂ j else P a (i₂.succAbove k) j
  have hsm : ∀ f : Fin (M + 1) → ℝ,
      (∑ k, if k = k₁ then f i₁ + f i₂ else f (i₂.succAbove k)) = ∑ i, f i := fun f => by
    simp_rw [show ∀ k, (if k = k₁ then f i₁ + f i₂ else f (i₂.succAbove k)) =
      f (i₂.succAbove k) + if k = k₁ then f i₂ else 0 from fun k => by
        by_cases h : k = k₁ <;> simp [h, hk₁],
      sum_add_distrib, sum_ite_eq', Finset.mem_univ, if_true]
    rw [add_comm, ← Fin.sum_univ_succAbove f i₂]
  have hcolA : ∀ a j, qf Q a j = qf P a j := fun a j => hsm (P a · j)
  have hcol : ∀ j, qk Q j = qk P j := fun j => by simp_rw [zn, hcolA]
  have hcell : ∀ k j, qb Q k j =
      if k = k₁ then qb P i₁ j + qb P i₂ j else qb P (i₂.succAbove k) j :=
    fun _ _ => by unfold qb Q; split_ifs <;> ring
  have hrow : ∀ k, qg Q k = if k = k₁ then qg P i₁ + qg P i₂ else
    qg P (i₂.succAbove k) :=
    fun _ => by unfold qg; simp_rw [hcell]; split_ifs <;> simp [sum_add_distrib]
  have hrowA : ∀ a k, qa Q a k =
      if k = k₁ then qa P a i₁ + qa P a i₂ else qa P a (i₂.succAbove k) :=
    fun _ _ => by unfold qa Q; split_ifs <;> simp [sum_add_distrib]
  have hQ : qn Q := ⟨fun _ _ _ => by
      dsimp [Q]; split_ifs <;> [exact add_nonneg (hP.1 _ _ _) (hP.1 _ _ _); exact hP.1 _ _ _],
    fun a => (sum_congr rfl fun k _ => hrowA a k).trans ((hsm (qa P a)).trans (hP.2 a))⟩
  have hHc : qc Q = qc P := by
    rw [kh hQ, kh hP, ← hsm fun i => qg P i *
      binaryEntropy (qe P i)]
    refine sum_congr rfl fun k _ => ?_
    by_cases hk : k = k₁
    · subst hk; simp only [qe, hrowA, hrow, ↓reduceIte]; unfold qe at hpost
      rw [show qa P 1 i₁ + qa P 1 i₂ = qa P 1 i₁ / qg P i₁ * (qg P i₁ +
        qg P i₂)
          by rw [mul_add, div_mul_cancel₀ _ hu₁.ne', hpost, div_mul_cancel₀ _ hu₂.ne'],
        mul_div_cancel_right₀ _ (add_pos hu₁ hu₂).ne', ← hpost, add_mul]
    · simp [qe, hrowA, hrow, hk]
  have hHd : qd Q = qd P := by unfold qd; simp_rw [hcolA, hcol]
  have hMI : qm Q ≤ qm P := by
    unfold qm; rw [ku (ws hQ).1,
      ku (ws hP).1, Fintype.sum_prod_type, Fintype.sum_prod_type]
    change _ ≤ ∑ i, ∑ j, qb P i j * log (qb P i j / (qg P i * qk P j))
    rw [← hsm fun i => ∑ j, qb P i j * log (qb P i j / (qg P i * qk P j))]
    refine sum_le_sum fun k _ => ?_
    change (∑ j, qb Q k j * log (qb Q k j / (qg Q k * qk Q j))) ≤ _
    simp_rw [hcol]
    by_cases hk : k = k₁
    · subst hk; rw [if_pos rfl, ← sum_add_distrib]; refine sum_le_sum fun j _ => ?_
      simp only [hcell, hrow, ↓reduceIte]; rcases eq_or_lt_of_le (kd hP j) with h0 | hcp
      · simp [(sum_eq_zero_iff_of_nonneg fun i _ => xr hP i j).mp h0.symm]
      · rcases eq_or_lt_of_le (xj hP i₁) with u1 | u1
        · simp [(sum_eq_zero_iff_of_nonneg fun k _ => xr hP i₁ k).mp u1.symm, ← u1]
        rcases eq_or_lt_of_le (xj hP i₂) with u2 | u2
        · simp [(sum_eq_zero_iff_of_nonneg fun k _ => xr hP i₂ k).mp u2.symm, ← u2]
        simpa only [add_mul] using
          zdq (xr hP i₁ j) (xr hP i₂ j) (mul_pos u1 hcp) (mul_pos u2 hcp)
    · simp [hcell, hrow, hk]
  exact ⟨Q, hQ, hHc, hHd, hMI, by unfold qp; rw [hHc, hHd]; linarith⟩

private def xl {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) : Prop :=
  (∀ i, 0 < qg P i) ∧ (∀ j, 0 < qk P j) ∧ StrictMono (qe P) ∧ StrictMono (qh P)

private lemma zgf : ∀ {M : ℕ} {f : Fin M → ℝ}, Function.Injective f →
    ∃ e : Fin M ≃ Fin M, StrictMono (f ∘ e)
  | 0, _, _ => ⟨Equiv.refl _, fun i => Fin.elim0 i⟩
  | M + 1, f, hinj => by
    obtain ⟨i₀, _, hmin⟩ := Finset.univ.exists_min_image f Finset.univ_nonempty
    let sw : Fin (M + 1) ≃ Fin (M + 1) := Equiv.swap 0 i₀
    have hg_inj : Function.Injective (fun k : Fin M => f (sw k.succ)) :=
      fun _ _ h => Fin.succ_injective _ (sw.injective (hinj h))
    obtain ⟨e', he'⟩ := zgf hg_inj
    let lift : Fin (M + 1) ≃ Fin (M + 1) :=
      ⟨Fin.cases 0 fun k => (e' k).succ, Fin.cases 0 fun k => (e'.symm k).succ,
        fun i => by refine Fin.cases rfl (fun _ => ?_) i; simp,
        fun i => by refine Fin.cases rfl (fun _ => ?_) i; simp⟩
    refine ⟨lift.trans sw, fun i j hij => ?_⟩
    revert hij
    refine Fin.cases ?_ (fun a => ?_) i <;> refine Fin.cases ?_ (fun b => ?_) j <;> intro hij
    · exact (lt_irrefl _ hij).elim
    · change f (sw 0) < f (sw (e' b).succ)
      have hle := hmin (sw (e' b).succ) (Finset.mem_univ _)
      rw [show sw 0 = i₀ from Equiv.swap_apply_left 0 i₀]
      exact lt_of_le_of_ne hle fun h => Fin.succ_ne_zero (e' b)
        (sw.injective (hinj (by rw [Equiv.swap_apply_left]; exact h.symm)))
    · exact (Nat.not_lt_zero _ hij).elim
    · exact he' (Fin.succ_lt_succ_iff.mp hij)

private lemma zdl {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hr : ∀ i, 0 < qg P i) (hc : ∀ j, 0 < qk P j)
    (hir : Function.Injective (qe P)) (hic : Function.Injective (qh P)) :
    ∃ (er : Fin M ≃ Fin M) (ec : Fin N ≃ Fin N), xl (zg er ec P) := by
  obtain ⟨er, her⟩ := zgf hir; obtain ⟨ec, hec⟩ := zgf hic
  have hrw : ∀ i, qg (zg er ec P) i = qg P (er i) := fun i =>
    Fintype.sum_equiv ec (fun j => qb P (er i) (ec j)) (fun j => qb P (er i) j) fun _ => rfl
  have hcw : ∀ j, qk (zg er ec P) j = qk P (ec j) := fun j =>
    Fintype.sum_equiv er (fun i => qb P (er i) (ec j)) (fun i => qb P i (ec j)) fun _ => rfl
  have hrp : qe (zg er ec P) = qe P ∘ er := funext fun i => by
    simp only [qe, Function.comp_apply, hrw]
    exact congrArg (· / qg P (er i))
      (Fintype.sum_equiv ec (fun j => P 1 (er i) (ec j)) (fun j => P 1 (er i) j) fun _ => rfl)
  have hcp : qh (zg er ec P) = qh P ∘ ec := funext fun j => by
    simp only [qh, Function.comp_apply, hcw]
    exact congrArg (· / qk P (ec j))
      (Fintype.sum_equiv er (fun i => P 1 (er i) (ec j)) (fun i => P 1 i (ec j)) fun _ => rfl)
  exact ⟨er, ec, fun i => (hrw i).symm ▸ hr (er i), fun j => (hcw j).symm ▸ hc (ec j),
    hrp ▸ her, hcp ▸ hec⟩

private lemma ky : ∀ s : ℕ, ∀ {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ},
    M + N = s → qn P →
    ∃ (M' N' : ℕ) (Q : Fin 2 → Fin M' → Fin N' → ℝ),
      M' + N' ≤ M + N ∧ qn Q ∧ xl Q ∧
      qc Q = qc P ∧ qd Q = qd P ∧ qm Q ≤ qm P ∧ qp Q ≤ qp P
  | s, M, N, P, hs, hP => by
    by_cases hzR : ∃ i : Fin M, qg P i = 0
    · rcases hzR with ⟨i₀, hi₀⟩
      obtain ⟨m, rfl⟩ : ∃ m, M = m + 1 := ⟨M - 1, (Nat.sub_add_cancel (Fin.pos i₀)).symm⟩
      rcases vx hP hi₀ with ⟨hQ, e1, e2, e3, e4, _, _⟩
      obtain ⟨M', N', R, hsz, hR, hsr, r1, r2, r3, r4⟩ := ky (m + N) rfl hQ
      exact ⟨M', N', R, by omega, hR, hsr, r1.trans e1, r2.trans e2, r3.trans e3.le, r4.trans e4.le⟩
    · by_cases hzC : ∃ j : Fin N, qk P j = 0
      · rcases hzC with ⟨j₀, hj₀⟩
        obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, (Nat.sub_add_cancel (Fin.pos j₀)).symm⟩
        rcases vx (zv hP) hj₀ with ⟨hQ, e1, e2, e3, e4, _, _⟩
        rcases xy P with ⟨t1, t2, t3, t4⟩
        rcases xy (zd j₀ (qo P)) with ⟨u1, u2, u3, u4⟩
        obtain ⟨M', N', R, hsz, hR, hsr, r1, r2, r3, r4⟩ :=
          ky (M + n) rfl (zv hQ)
        exact ⟨M', N', R, by omega, hR, hsr, by linarith, by linarith, by linarith, by linarith⟩
      · have hr : ∀ i, 0 < qg P i := fun i =>
          lt_of_le_of_ne (xj hP i) fun h => hzR ⟨i, h.symm⟩
        have hc : ∀ j, 0 < qk P j := fun j =>
          lt_of_le_of_ne (kd hP j) fun h => hzC ⟨j, h.symm⟩
        by_cases heR : ∃ i₁ i₂ : Fin M, i₁ ≠ i₂ ∧ qe P i₁ = qe P i₂
        · rcases heR with ⟨i₁, i₂, hne, hp⟩
          obtain ⟨m, rfl⟩ : ∃ m, M = m + 1 := ⟨M - 1, (Nat.sub_add_cancel (Fin.pos i₁)).symm⟩
          obtain ⟨Q, hQ, e1, e2, e3, e4⟩ := zdi hP hne (hr i₁) (hr i₂) hp
          obtain ⟨M', N', R, hsz, hR, hsr, r1, r2, r3, r4⟩ := ky (m + N) rfl hQ
          exact ⟨M', N', R, by omega, hR, hsr, r1.trans e1, r2.trans e2, r3.trans e3, r4.trans e4⟩
        · by_cases heC : ∃ j₁ j₂ : Fin N, j₁ ≠ j₂ ∧ qh P j₁ = qh P j₂
          · rcases heC with ⟨j₁, j₂, hne, hp⟩
            obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, (Nat.sub_add_cancel (Fin.pos j₁)).symm⟩
            obtain ⟨Q, hQ, e1, e2, e3, e4⟩ :=
              zdi (zv hP) hne (hc j₁) (hc j₂) hp
            rcases xy P with ⟨t1, t2, t3, t4⟩
            rcases xy Q with ⟨u1, u2, u3, u4⟩
            obtain ⟨M', N', R, hsz, hR, hsr, r1, r2, r3, r4⟩ :=
              ky (M + n) rfl (zv hQ)
            exact ⟨M', N', R, by omega, hR, hsr, by linarith, by linarith, by linarith, by linarith⟩
          · have hir : Function.Injective (qe P) := fun i₁ i₂ h =>
              by_contra fun hne => heR ⟨i₁, i₂, hne, h⟩
            have hic : Function.Injective (qh P) := fun j₁ j₂ h =>
              by_contra fun hne => heC ⟨j₁, j₂, hne, h⟩
            obtain ⟨er, ec, hsr⟩ := zdl hr hc hir hic
            rcases kn er ec P with ⟨e1, e2, e3, e4⟩
            exact ⟨M, N, zg er ec P, le_rfl, kr er ec hP, hsr,
              e1, e2, e3.le, e4.le⟩

private lemma zfq {M N : ℕ} (hM : 0 < M) (hN : 0 < N) :
    ∃ P : Fin 2 → Fin M → Fin N → ℝ, qn P ∧
      ∀ Q : Fin 2 → Fin M → Fin N → ℝ, qn Q → qp P ≤ qp Q := by
  have hcl : IsClosed {P : Fin 2 → Fin M → Fin N → ℝ | qn P} := by
    have he : {P : Fin 2 → Fin M → Fin N → ℝ | qn P} =
        (⋂ (a) (i) (j), {P | 0 ≤ P a i j}) ∩ ⋂ a, {P | (∑ i, ∑ j, P a i j) = 1 / 2} := by
      ext; simp [qn]
    rw [he]; exact (isClosed_iInter fun a => isClosed_iInter fun i => isClosed_iInter fun j =>
      isClosed_le continuous_const (by fun_prop)).inter
      (isClosed_iInter fun a => isClosed_eq (by fun_prop) continuous_const)
  have hcomp : IsCompact {P : Fin 2 → Fin M → Fin N → ℝ | qn P} :=
    (isCompact_univ_pi fun _ => isCompact_univ_pi fun _ =>
      isCompact_univ_pi fun _ => isCompact_Icc (a := (0 : ℝ)) (b := 1)).of_isClosed_subset hcl
      fun P hP a _ i _ j _ => ⟨hP.1 a i j, ((single_le_sum (fun k _ => hP.1 a i k)
        (Finset.mem_univ j)).trans (single_le_sum (fun l _ => sum_nonneg fun k _ =>
        hP.1 a l k) (Finset.mem_univ i))).trans (by linarith [hP.2 a])⟩
  have hne : ({P : Fin 2 → Fin M → Fin N → ℝ | qn P}).Nonempty :=
    ⟨fun _ i j => if i = ⟨0, hM⟩ ∧ j = ⟨0, hN⟩ then 1 / 2 else 0,
      fun _ _ _ => by dsimp; split_ifs <;> norm_num,
      fun _ => by
        rw [sum_eq_single ⟨0, hM⟩ (fun _ _ h => sum_eq_zero fun _ _ => by simp [h]) (fun h => (h
          (Finset.mem_univ _)).elim)]
        simp⟩
  have ce : ∀ {f : (Fin 2 → Fin M → Fin N → ℝ) → ℝ}, Continuous f → (∀ P, qn P → 0 ≤ f P) →
      ContinuousOn (fun P => entropyTerm (f P)) {P | qn P} :=
    fun hf h => xn.comp hf.continuousOn h
  have cHc : ContinuousOn qc {P | qn P} := continuousOn_finsetSum _ fun i _ =>
    ((ce (by unfold qa; fun_prop) fun _ h => xc h 0 i).add
      (ce (by unfold qa; fun_prop) fun _ h => xc h 1 i)).sub
      (ce (by unfold qg qb; fun_prop) fun _ h => xj h i)
  have cHd : ContinuousOn qd {P | qn P} := continuousOn_finsetSum _ fun j _ =>
    ((ce (by unfold qf; fun_prop) fun _ h => xg h 0 j).add
      (ce (by unfold qf; fun_prop) fun _ h => xg h 1 j)).sub
      (ce (by unfold qk qb; fun_prop) fun _ h => kd h j)
  have cMI : ContinuousOn qm {P | qn P} :=
    ((continuousOn_finsetSum _ fun i _ =>
        ce (by unfold qg qb; fun_prop) fun _ h => xj h i).add
      (continuousOn_finsetSum _ fun j _ =>
        ce (by unfold qk qb; fun_prop) fun _ h => kd h j)).sub
      (continuousOn_finsetSum _ fun ij _ => ce (by unfold qb; fun_prop)
        fun _ h => xr h ij.1 ij.2)
  obtain ⟨P, hP, hmin⟩ := hcomp.exists_isMinOn hne (cMI.sub fun Q hQ =>
    ContinuousWithinAt.comp (f := fun R => (qc R, qd R))
      (ke (qc Q, qd Q) ⟨wj hQ, vz hQ⟩)
      ((cHc Q hQ).prodMk (cHd Q hQ)) fun _ h => ⟨wj h, vz h⟩)
  exact ⟨P, hP, fun _ hQ => hmin hQ⟩

private lemma zgg {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hP : qn P) (hnot : ¬(qc P ∈ Ioo 0 (log 2) ∧ qd P ∈ Ioo 0 (log 2) ∧
      halfCoordInv (qd P) * halfCoordInv (qc P) < 1 / 2)) : 0 ≤ qp P := by
  have hx := wj hP; have hy := vz hP
  by_cases hp : 1 / 2 ≤ halfCoordInv (qd P) * halfCoordInv (qc P)
  · unfold qp halfEnvelopeSurface
    rw [(xz (qs hy) (qs hx)).mpr hp,
      sub_zero]
    exact vl (ws hP)
  have hx2 : qc P < log 2 := lt_of_le_of_ne hx.2 fun h => hp
    (by rw [h, vi, mul_one]; exact (qs hy).1)
  have hy2 : qd P < log 2 := lt_of_le_of_ne hy.2 fun h => hp
    (by rw [h, vi, one_mul]; exact (qs hx).1)
  have hc0 : ∀ {A B : ℕ} {R : Fin 2 → Fin A → Fin B → ℝ}, qn R → qc R = 0 →
      0 ≤ qp R := fun hR h0 => by
    obtain ⟨M', N', Q, _, hQ, ⟨hrQ, _, smR, _⟩, eHc, _, _, eG⟩ := ky _ rfl hR
    refine le_trans ?_ eG; have hQ0 := eHc.trans h0
    have hp01 : ∀ i, qe Q i = 0 ∨ qe Q i = 1 := fun i =>
      (zhn (xf hQ i).1 (xf hQ i).2).mp
        (((mul_eq_zero.mp ((sum_eq_zero_iff_of_nonneg fun k _ => mul_nonneg (xj hQ k)
          (zeu (xf hQ k).1 (xf hQ k).2)).mp
          ((kh hQ).symm.trans hQ0) i (Finset.mem_univ i))).resolve_left (hrQ i).ne'))
    obtain rfl : M' = 2 := by
      have := (kq hQ).1
      have : M' ≤ 2 := by_contra fun h => by
        have a := smR (show (⟨0, by omega⟩ : Fin M') < ⟨1, by omega⟩ by simp)
        have b := smR (show (⟨1, by omega⟩ : Fin M') < ⟨2, by omega⟩ by simp)
        rcases hp01 ⟨0, by omega⟩ with e | e <;> rcases hp01 ⟨1, by omega⟩ with f | f <;>
          rcases hp01 ⟨2, by omega⟩ with g | g <;> linarith
      by_contra h; obtain rfl : M' = 1 := by omega
      have : qe Q 0 = 1 / 2 := by
        unfold qe; rw [show qa Q 1 0 = 1 / 2 by simpa [qa] using hQ.2 1,
          show qg Q 0 = 1 by simpa using vb hQ, div_one]
      rcases hp01 0 with e | e <;> linarith
    have hlt := smR Fin.zero_lt_one
    obtain ⟨p0, p1⟩ : qe Q 0 = 0 ∧ qe Q 1 = 1 := by
      rcases hp01 0 with a | a <;> rcases hp01 1 with b | b <;> first | exact ⟨a, b⟩ | linarith
    have z10 : ∀ j, Q 1 0 j = 0 := fun j => (sum_eq_zero_iff_of_nonneg fun k _ => hQ.1 1 0 k).mp
      ((div_eq_zero_iff.mp p0).resolve_right (hrQ 0).ne') j (Finset.mem_univ j)
    have z01 : ∀ j, Q 0 1 j = 0 := fun j => (sum_eq_zero_iff_of_nonneg fun k _ => hQ.1 0 1 k).mp
      (by have e1 : qa Q 1 1 = qg Q 1 := (div_eq_one_iff_eq (hrQ 1).ne').mp p1
          have e2 := zl Q 1; unfold qa at e1 e2; linarith) j (Finset.mem_univ j)
    have r0 : qg Q 0 = 1 / 2 := by
      have s0 := hQ.2 0; rw [Fin.sum_univ_two] at s0
      rw [zl]; dsimp only [qa]
      simp only [z01, z10, sum_const_zero, add_zero] at s0 ⊢
      exact s0
    have r1 : qg Q 1 = 1 / 2 := by
      have := vb hQ; rw [Fin.sum_univ_two, r0] at this; linarith
    have hmi : qm Q = log 2 - qd Q := by
      unfold qm mutualInfo shannonEntropy qd
      rw [show (∑ c, entropyTerm (∑ d, qb Q c d)) = log 2 by
        rw [Fin.sum_univ_two]; change entropyTerm (qg Q 0) + entropyTerm (qg Q 1) = _
        rw [r0, r1, xu]; ring, Fintype.sum_prod_type, Fin.sum_univ_two]
      simp only [qb, qf, Fin.sum_univ_two, z10, z01, add_zero, zero_add,
        sum_sub_distrib, sum_add_distrib]; unfold qk qb
      simp only [Fin.sum_univ_two, z10, z01, add_zero, zero_add]; ring
    unfold qp halfEnvelopeSurface
    rw [hQ0, vn, zcm (qs (vz hQ)),
      zm (vz hQ), hmi, sub_self]
  rcases eq_or_lt_of_le hx.1 with h0 | hxp; · exact hc0 hP h0.symm
  rcases eq_or_lt_of_le hy.1 with h0 | hyp
  · rw [← (xy P).2.2.2]; exact hc0 (zv hP) h0.symm
  exact (hnot ⟨⟨hxp, hx2⟩, ⟨hyp, hy2⟩, lt_of_not_ge hp⟩).elim

private lemma zge : ∀ m : ℕ, ∀ L : Fin m → Fin (m + 1) → ℝ,
    ∃ v : Fin (m + 1) → ℝ, (∃ r, v r ≠ 0) ∧ ∀ k, (∑ r, L k r * v r) = 0
  | 0, _ => ⟨fun _ => 1, ⟨0, one_ne_zero⟩, fun k => Fin.elim0 k⟩
  | m + 1, L => by
    by_cases h0 : ∀ r, L 0 r = 0
    · obtain ⟨u, ⟨s, hs⟩, hu⟩ := zge m fun k r => L k.succ r.castSucc
      refine ⟨Fin.snoc u 0, ⟨s.castSucc, by simpa using hs⟩, Fin.cases (by simp [h0]) fun k => ?_⟩
      rw [Fin.sum_univ_castSucc]; simpa using hu k
    · obtain ⟨r₀, hr₀⟩ : ∃ r₀, L 0 r₀ ≠ 0 := by_contra fun h => h0 fun r => by_contra fun g => h ⟨r,
        g⟩
      let e : Fin (m + 2) ≃ Fin (m + 2) := Equiv.swap 0 r₀
      have he0 : L 0 (e 0) ≠ 0 := by simpa [e] using hr₀
      obtain ⟨u, ⟨s, hs⟩, hu⟩ := zge m fun k t =>
        L k.succ (e t.succ) - L k.succ (e 0) / L 0 (e 0) * L 0 (e t.succ)
      let v' : Fin (m + 2) → ℝ := Fin.cons (-(∑ t : Fin (m + 1), L 0 (e t.succ) * u t) /
        L 0 (e 0)) u
      refine ⟨v' ∘ e.symm, ⟨e s.succ, by simpa [v'] using hs⟩, fun k => ?_⟩
      rw [← Fintype.sum_equiv e _ _ fun _ => rfl]; simp only [Function.comp_apply,
        Equiv.symm_apply_apply]
      rw [Fin.sum_univ_succ]; refine Fin.cases (by
        have hne : L 0 (e 0) ≠ 0 := by simpa [e] using hr₀
        simp only [v', Fin.cons_zero, Fin.cons_succ]; field_simp; ring) (fun j => ?_) k
      simpa only [v', Fin.cons_zero, Fin.cons_succ, sub_mul, sum_sub_distrib, mul_assoc,
        ← mul_sum, show L j.succ (e 0) * (-(∑ t, L 0 (e t.succ) * u t) / L 0 (e 0)) +
          ∑ t, L j.succ (e t.succ) * u t = ∑ t, L j.succ (e t.succ) * u t -
          L j.succ (e 0) / L 0 (e 0) * ∑ t, L 0 (e t.succ) * u t by field_simp; ring] using hu j

private lemma zhq (L₁ L₂ L₃ : Fin 4 → ℝ) : ∃ v : Fin 4 → ℝ, (∃ r, v r ≠ 0) ∧
      (∑ r, L₁ r * v r) = 0 ∧ (∑ r, L₂ r * v r) = 0 ∧ (∑ r, L₃ r * v r) = 0 := by
  obtain ⟨v, hnz, h⟩ := zge 3 ![L₁, L₂, L₃]; exact ⟨v, hnz, h 0, h 1, h 2⟩

private def zr {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (i : Fin M) (j : Fin N) : Prop :=
  0 < P 0 i j ∧ 0 < P 1 i j

private def zp {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (lam mu : ℝ) (D : Fin 2 → ℝ) : Prop :=
  0 < D 0 ∧ 0 < D 1 ∧
  (∀ i j, D 0 * (1 - qe P i) ^ lam * (1 - qh P j) ^ mu ≤
      qb P i j / (qg P i * qk P j) ∧
    (0 < P 0 i j → D 0 * (1 - qe P i) ^ lam * (1 - qh P j) ^ mu =
      qb P i j / (qg P i * qk P j))) ∧
  (∀ i j, D 1 * qe P i ^ lam * qh P j ^ mu ≤ qb P i j / (qg P i * qk P j) ∧
    (0 < P 1 i j → D 1 * qe P i ^ lam * qh P j ^ mu =
      qb P i j / (qg P i * qk P j)))

private lemma vf (c s : ℝ) (h : 0 < c ∨ s = 0) :
    HasDerivAt (fun ε => entropyTerm (c + s * ε)) (if s = 0 then 0 else (-log c - 1) * s) 0 := by
  by_cases hs : s = 0
  · simp only [hs, ↓reduceIte, zero_mul, add_zero]; exact hasDerivAt_const 0 _
  · rw [if_neg hs]; have hc := h.resolve_right hs
    have h1 : HasDerivAt (fun ε : ℝ => c + s * ε) s 0 :=
      (((hasDerivAt_id' (0 : ℝ)).const_mul s).const_add c).congr_deriv (mul_one s)
    have h2 := (xk (show 0 < c + s * 0 by simpa using hc)).comp (0 : ℝ) h1
    simpa only [Function.comp_def, mul_zero, add_zero] using h2

private lemma kp {ι : Type*} [Fintype ι] [DecidableEq ι] (f : ι → ℝ)
    (r r₀ : ι) (hr : 0 < f r) (hr0 : 0 < f r₀) :
    HasDerivAt (fun ε => ∑ k, entropyTerm (f k + ((if k = r then 1 else 0) -
      (if k = r₀ then (1 : ℝ) else 0)) * ε)) (log (f r₀) - log (f r)) 0 := by
  refine (HasDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) => vf (f k) _ (by
    by_cases h1 : k = r; · exact Or.inl (h1 ▸ hr)
    by_cases h2 : k = r₀; · exact Or.inl (h2 ▸ hr0)
    exact Or.inr (by simp [h1, h2]))).congr_deriv ?_
  by_cases hrr : r = r₀
  · subst hrr; simp
  · have hpt : ∀ k, (if ((if k = r then (1 : ℝ) else 0) - (if k = r₀ then 1 else 0)) = 0 then 0
        else (-log (f k) - 1) * ((if k = r then 1 else 0) - (if k = r₀ then 1 else 0))) =
        (if k = r then -log (f r) - 1 else 0) + (if k = r₀ then log (f r₀) + 1 else 0) :=
      fun k => by
        by_cases h1 : k = r; · subst h1; simp [hrr]
        by_cases h2 : k = r₀; · subst h2; simp [h1]; ring
        simp [h1, h2]
    simp_rw [hpt, sum_add_distrib, sum_ite_eq', Finset.mem_univ, if_true]; ring

private def zi {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) (a : Fin 2) (i i₀ : Fin M)
    (j j₀ : Fin N) (ε : ℝ) : Fin 2 → Fin M → Fin N → ℝ :=
  fun a' i' j' => P a' i' j' +
    if a' = a then ((if i' = i ∧ j' = j then 1 else 0) - (if i' = i₀ ∧ j' = j₀ then 1 else 0)) * ε
    else 0

private lemma zbs {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P)
    (a : Fin 2) (i i₀ : Fin M) (j j₀ : Fin N) :
    zi P a i i₀ j j₀ 0 = P ∧
    (∀ ε, 0 ≤ ε → ε ≤ P a i₀ j₀ → qn (zi P a i i₀ j j₀ ε)) ∧
    (∀ ε a' i', qa (zi P a i i₀ j j₀ ε) a' i' = qa P a' i' +
      (if a' = a then (if i' = i then 1 else 0) - (if i' = i₀ then (1 : ℝ) else 0) else 0) * ε) ∧
    (∀ ε a' j', qf (zi P a i i₀ j j₀ ε) a' j' = qf P a' j' +
      (if a' = a then (if j' = j then 1 else 0) - (if j' = j₀ then (1 : ℝ) else 0) else 0) * ε) ∧
    (∀ ε i' j', qb (zi P a i i₀ j j₀ ε) i' j' = qb P i' j' +
      ((if i' = i ∧ j' = j then 1 else 0) - (if i' = i₀ ∧ j' = j₀ then (1 : ℝ) else 0)) * ε) ∧
    (∀ ε i', qg (zi P a i i₀ j j₀ ε) i' = qg P i' +
      ((if i' = i then 1 else 0) - (if i' = i₀ then (1 : ℝ) else 0)) * ε) ∧
    (∀ ε j', qk (zi P a i i₀ j j₀ ε) j' = qk P j' +
      ((if j' = j then 1 else 0) - (if j' = j₀ then (1 : ℝ) else 0)) * ε) := by
  have hra : ∀ {A B : ℕ} (Q : Fin 2 → Fin A → Fin B → ℝ) r r₀ c c₀ ε a' r',
      qa (zi Q a r r₀ c c₀ ε) a' r' = qa Q a' r' +
        (if a' = a then (if r' = r then 1 else 0) - (if r' = r₀ then (1 : ℝ) else 0) else 0) * ε :=
    fun {A B} Q r r₀ c c₀ ε a' r' => by
      unfold qa zi
      by_cases ha : a' = a
      · subst ha; simp only [↓reduceIte, sub_mul, sum_add_distrib, sum_sub_distrib]
        have hs : ∀ (x : Fin A) (y : Fin B), (∑ c', (if r' = x ∧ c' = y then (1 : ℝ) else 0) * ε) =
            (if r' = x then 1 else 0) * ε := fun x y => by
          rw [← sum_mul]; by_cases h : r' = x
          · rw [if_pos h, sum_eq_single y (fun _ _ g => if_neg fun q => g q.2)
              (fun g => (g (Finset.mem_univ y)).elim), if_pos ⟨h, rfl⟩]
          · rw [if_neg h, sum_eq_zero fun _ _ => if_neg fun q => h q.1]
        rw [hs r c, hs r₀ c₀]
      · simp [ha]
  have hca : ∀ ε a' j', qf (zi P a i i₀ j j₀ ε) a' j' = qf P a' j' +
      (if a' = a then (if j' = j then 1 else 0) - (if j' = j₀ then (1 : ℝ) else 0) else 0) * ε :=
    fun ε a' j' => by
      simpa only [qf, qa, zi, qo, and_comm] using
        hra (qo P) j j₀ i i₀ ε a' j'
  have hrw : ∀ ε i', qg (zi P a i i₀ j j₀ ε) i' = qg P i' +
      ((if i' = i then 1 else 0) - (if i' = i₀ then (1 : ℝ) else 0)) * ε := fun ε i' => by
    rw [zl, zl, hra, hra]; fin_cases a <;> simp <;> ring
  have hcl : ∀ ε j', qk (zi P a i i₀ j j₀ ε) j' = qk P j' +
      ((if j' = j then 1 else 0) - (if j' = j₀ then (1 : ℝ) else 0)) * ε := fun ε j' => by
    rw [zn, zn, hca, hca]; fin_cases a <;> simp <;> ring
  refine ⟨by ext; simp [zi], fun ε h0 h1 => ⟨fun a' i' j' => ?_, fun a' => ?_⟩,
    hra P i i₀ j j₀, hca, fun ε i' j' => by unfold qb zi; fin_cases a <;> simp <;> ring,
    hrw, hcl⟩
  · unfold zi; by_cases ha : a' = a
    · subst ha; simp only [↓reduceIte]
      have base := hP.1 a' i' j'
      by_cases h2 : i' = i ∧ j' = j <;> by_cases h3 : i' = i₀ ∧ j' = j₀
      · rw [if_pos h2, if_pos h3]; linarith
      · rw [if_pos h2, if_neg h3]; linarith
      · rw [if_neg h2, if_pos h3]; rcases h3 with ⟨rfl, rfl⟩; linarith
      · rw [if_neg h2, if_neg h3]; linarith
    · simp [ha, hP.1 a' i' j']
  · change (∑ i', qa (zi P a i i₀ j j₀ ε) a' i') = 1 / 2
    have hp2 : (∑ i', qa P a' i') = 1 / 2 := hP.2 a'
    simp_rw [hra]; by_cases ha : a' = a
    · subst ha; simp only [↓reduceIte, sum_add_distrib, ← sum_mul, sum_sub_distrib,
        sum_ite_eq', Finset.mem_univ]; linarith
    · simp only [ha, ↓reduceIte, zero_mul, add_zero]; exact hp2

private lemma zhc {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1) (hβ : β ∈ Ioo (1 / 2) 1)
    (hxy : α * β < 1 / 2) :
    (1 / 2 : ℝ) * log (4 * qz (1 - qy α β) (1 - qv α β)
      ((2 * α - 1) / (2 * α)) ((2 * β - 1) / (2 * β))) =
    halfEnvelopeFormula α β + qy α β * halfCoordMap β + qv α β * halfCoordMap α := by
  let s := 3 / 2 - α - β; have hs : 0 < s := xo hα.2.le hβ.2.le hxy
  have hside : ∀ {u v : ℝ}, u ∈ Ioo (1 / 2) 1 → v ∈ Ioo (1 / 2) 1 → u * v < 1 / 2 →
      let w := (2 * v - 1) / (2 * v); let l := qy u v
      w ∈ Ioo 0 1 ∧ 1 - w = 1 / (2 * v) ∧ log w = log (v - 1 / 2) - log v ∧
      log (1 - w) = -log 2 - log v ∧ w ^ (1 - l) = (3 / 2 - u - v) / (1 - v) ∧
      l * halfCoordMap v = (v - 1 / 2) * (log ((3 / 2 - u - v) / (1 - v)) - log w) -
        (1 / 2) * (l * log (1 - w)) := by
    intro u v hu hv huv w l; have hv0 : 0 < v := by linarith [hv.1]
    have hw : w ∈ Ioo 0 1 := ⟨div_pos (by linarith [hv.1]) (by linarith),
      (div_lt_one (by linarith)).mpr (by linarith)⟩
    have h1w : 1 - w = 1 / (2 * v) := by dsimp [w]; field_simp; ring
    have hlw : log w = log (v - 1 / 2) - log v := by
      rw [show w = (v - 1 / 2) / v by dsimp [w]; field_simp,
        log_div (by linarith [hv.1]) hv0.ne']
    have hl1w : log (1 - w) = -log 2 - log v := by
      rw [h1w, one_div, log_inv, log_mul two_ne_zero hv0.ne']; ring
    have hlg : (1 - l) * log w = log ((3 / 2 - u - v) / (1 - v)) := by
      dsimp [l]; rw [jd hu hv huv, show log w = -log (2 * v / (2 * v - 1)) by
        dsimp [w]; rw [log_div (by linarith [hv.1]) (by linarith [hv.1]),
          log_div (by linarith [hv.1]) (by linarith [hv.1])]; ring]
      have := (xe hv.1).ne'; field_simp; ring
    have hsp := xo hu.2.le hv.2.le huv
    refine ⟨hw, h1w, hlw, hl1w, by rw [rpow_def_of_pos hw.1, mul_comm, hlg,
      exp_log (div_pos hsp (sub_pos.mpr hv.2))], ?_⟩
    rw [show log ((3 / 2 - u - v) / (1 - v)) - log w = -l * log w by linarith,
      hlw, hl1w]; unfold halfCoordMap entropyTerm
    have hl2 : log (1 / 2) = -log 2 := by rw [one_div, log_inv]
    rw [hl2]; ring
  rcases hside hα hβ hxy with ⟨hyW, _, hly, hl1y, hyP, hlL⟩
  rcases hside hβ hα (mul_comm α β ▸ hxy) with ⟨hxW, _, hlx, hl1x, hxP, hmL⟩
  rw [show (3 / 2 - β - α : ℝ) = s by dsimp [s]; ring] at hxP hmL
  have h1α := sub_pos.mpr hα.2; have h1β := sub_pos.mpr hβ.2
  have h4 : 4 * qz (1 - qy α β) (1 - qv α β) ((2 * α - 1) / (2 * α))
      ((2 * β - 1) / (2 * β)) = (s / ((1 - α) * (1 - β))) *
      (2 * (1 - (2 * α - 1) / (2 * α)) ^ (1 - qv α β) *
        (1 - (2 * β - 1) / (2 * β)) ^ (1 - qy α β)) := by
    unfold qz qv; rw [hxP, hyP]; have := h1α.ne'; have := h1β.ne'; dsimp [s]; field_simp; ring
  have hpα := rpow_pos_of_pos (sub_pos.mpr hxW.2) (1 - qv α β)
  have hpβ := rpow_pos_of_pos (sub_pos.mpr hyW.2) (1 - qy α β)
  rw [h4, log_mul (div_pos hs (mul_pos h1α h1β)).ne' (by positivity),
    log_div hs.ne' (mul_pos h1α h1β).ne', log_mul h1α.ne' h1β.ne', log_mul (by positivity) hpβ.ne',
    log_mul two_ne_zero (rpow_pos_of_pos (sub_pos.mpr hxW.2) _).ne',
    log_rpow (sub_pos.mpr hxW.2), log_rpow (sub_pos.mpr hyW.2), hlL,
    show qv α β * halfCoordMap α = _ from hmL,
    show halfEnvelopeFormula α β = _ from if_pos hxy.le,
    log_div hs.ne' h1α.ne', log_div hs.ne' h1β.ne', xu, hlx, hly, hl1x, hl1y]
  unfold binaryEntropy entropyTerm qv; dsimp only [s]
  ring

private lemma zgv {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hP : qn P) (hsr : xl P)
    (hmin : ∀ Q : Fin 2 → Fin M → Fin N → ℝ, qn Q → qp P ≤ qp Q)
    (hgap : qp P ≤ 0) (hx : qc P ∈ Ioo 0 (log 2)) (hy : qd P ∈ Ioo 0 (log 2))
    (hxy : halfCoordInv (qd P) * halfCoordInv (qc P) < 1 / 2) :
    let α := halfCoordInv (qd P); let β := halfCoordInv (qc P)
    let lam := qy α β; let mu := qv α β
    2 ≤ M ∧ 2 ≤ N ∧ (∀ i j, 0 < qb P i j) ∧ ∃ D : Fin 2 → ℝ, zp P lam mu D ∧
      D 0 * D 1 / 4 ≤ qz (1 - lam) (1 - mu) ((2 * α - 1) / (2 * α)) ((2 * β - 1) / (2 * β)) := by
  intro α β lam mu; rcases hsr with ⟨hrp, hcp, _, _⟩
  have hα := qx hy; have hβ := qx hx
  have hlam := va hα hβ hxy; have hmu := kt hα hβ hxy
  have hge2 : ∀ {A B : ℕ} {Q : Fin 2 → Fin A → Fin B → ℝ}, qn Q →
      qc Q < log 2 → 2 ≤ A := fun {A _ Q} hQ hlt => by
    have := (kq hQ).1; by_contra h; obtain rfl : A = 1 := by omega
    have hr1 : qg Q 0 = 1 := by simpa using vb hQ
    have ha1 : qa Q 1 0 = 1 / 2 := by simpa [qa] using hQ.2 1
    rw [kh hQ, Fin.sum_univ_one, qe, ha1, hr1, one_mul, div_one,
      zba] at hlt; exact hlt.false
  have hex_pos : ∀ a : Fin 2, ∃ i₀ j₀, 0 < P a i₀ j₀ := fun a => by_contra fun hall => by
    have : (∑ i', ∑ j', P a i' j') = 0 := sum_eq_zero fun i' _ => sum_eq_zero
      fun j' _ => le_antisymm (le_of_not_gt fun hp => hall ⟨i', j', hp⟩) (hP.1 a i' j')
    linarith [hP.2 a]
  have hrA_pos : ∀ {a i j}, 0 < P a i j → 0 < qa P a i := fun {a i j} hp =>
    hp.trans_le (single_le_sum (fun j' _ => hP.1 a i j') (Finset.mem_univ j))
  have hcA_pos : ∀ {a i j}, 0 < P a i j → 0 < qf P a j := fun {a i j} hp =>
    hp.trans_le (single_le_sum (fun i' _ => hP.1 a i' j) (Finset.mem_univ i))
  have hcell_pos : ∀ i j, 0 < qb P i j := fun i j =>
    lt_of_le_of_ne (xr hP i j) fun h0 => by
      have hcz := h0.symm
      obtain ⟨a, hai⟩ : ∃ a, 0 < qa P a i := by
        have := hrp i; rw [zl] at this
        by_cases h : 0 < qa P 0 i; · exact ⟨0, h⟩
        exact ⟨1, by linarith [xc hP 0 i]⟩
      obtain ⟨i₀, j₀, hp0⟩ := hex_pos a
      rcases zbs hP a i i₀ j j₀ with ⟨h0P, hht, hra, hca, hce, hrw, hcl⟩
      have hne : (i, j) ≠ (i₀, j₀) := fun he => by
        rcases Prod.mk.inj he with ⟨rfl, rfl⟩; unfold qb at hcz
        fin_cases a <;> dsimp only [Fin.zero_eta, Fin.mk_one, Fin.isValue] at hp0 <;>
          linarith [hP.1 0 i j, hP.1 1 i j]
      have hc0 : 0 < qb P i₀ j₀ := by
        unfold qb; fin_cases a <;> dsimp only [Fin.zero_eta, Fin.mk_one, Fin.isValue] at hp0 <;>
          linarith [hP.1 0 i₀ j₀, hP.1 1 i₀ j₀]
      let Q := zi P a i i₀ j j₀; let MIr (ε : ℝ) := qm (Q ε) + entropyTerm ε
      obtain ⟨C₁, hC₁⟩ : ∃ C₁, HasDerivAt MIr C₁ 0 := ⟨_, (((HasDerivAt.fun_sum fun i' _ =>
          vf (qg P i') ((if i' = i then 1 else 0) - (if i' = i₀ then 1 else 0))
            (Or.inl (hrp i'))).add (HasDerivAt.fun_sum fun j' _ =>
          vf (qk P j') ((if j' = j then 1 else 0) - (if j' = j₀ then 1 else 0))
            (Or.inl (hcp j')))).sub (HasDerivAt.fun_sum
          fun pq (hpq : pq ∈ Finset.univ.erase (i, j)) => vf (qb P pq.1 pq.2)
            ((if pq.1 = i ∧ pq.2 = j then 1 else 0) - (if pq.1 = i₀ ∧ pq.2 = j₀ then 1 else 0))
            (by by_cases h2 : pq.1 = i₀ ∧ pq.2 = j₀; · exact Or.inl (h2.1 ▸ h2.2 ▸ hc0)
                have h1 : ¬(pq.1 = i ∧ pq.2 = j) := fun h =>
                  (ne_of_mem_erase hpq) (Prod.ext h.1 h.2)
                exact Or.inr (by simp [h1, h2])))).congr_of_eventuallyEq (Eventually.of_forall
          fun ε => by
            have hij : qb (Q ε) i j = ε := by
              rw [hce, hcz, if_pos ⟨rfl, rfl⟩, if_neg fun h => hne (Prod.ext h.1 h.2)]; ring
            have hse : (∑ pq : Fin M × Fin N, entropyTerm (qb (Q ε) pq.1 pq.2)) =
                entropyTerm ε + ∑ pq ∈ Finset.univ.erase (i, j),
                  entropyTerm (qb (Q ε) pq.1 pq.2) := by
              rw [← add_sum_erase _ _ (Finset.mem_univ (i, j)), hij]
            dsimp only [MIr]; unfold qm mutualInfo shannonEntropy
            have er : (∑ i', entropyTerm (∑ j', qb (Q ε) i' j')) = _ :=
              sum_congr rfl fun k _ => congrArg entropyTerm (hrw ε k)
            have ec : (∑ j', entropyTerm (∑ i', qb (Q ε) i' j')) = _ :=
              sum_congr rfl fun k _ => congrArg entropyTerm (hcl ε k)
            have es : (∑ pq ∈ Finset.univ.erase (i, j), entropyTerm (qb (Q ε) pq.1 pq.2)) = _ :=
              sum_congr rfl fun pq _ => congrArg entropyTerm (hce ε pq.1 pq.2)
            simp only [Pi.add_apply, Pi.sub_apply]; rw [hse, er, ec, es]; ring)⟩
      obtain ⟨C₂, hC₂⟩ : ∃ C₂, HasDerivAt (fun ε => qc (Q ε)) C₂ 0 := by
        have ht : ∀ a' i', ∃ d', HasDerivAt (fun ε => entropyTerm (qa (Q ε) a' i')) d' 0 :=
          fun a' i' => ⟨_, by
            dsimp only [Q]; simp_rw [hra]; refine vf _ _ ?_
            by_cases ha : a' = a; swap; · exact Or.inr (by simp [ha])
            subst ha; by_cases h1 : i' = i; · exact Or.inl (h1 ▸ hai)
            by_cases h2 : i' = i₀; · exact Or.inl (h2 ▸ hrA_pos hp0)
            exact Or.inr (by simp [h1, h2])⟩
        choose d0 hd0 using ht 0; choose d1 hd1 using ht 1
        exact ⟨_, HasDerivAt.fun_sum fun i' _ => ((hd0 i').add (hd1 i')).sub
          (by dsimp only [Q]; simp_rw [hrw]; exact vf _ _ (Or.inl (hrp i')))⟩
      let cc : ℝ := if qf P a j = 0 then 1 else 0
      let Hdr (ε : ℝ) := qd (Q ε) - cc * entropyTerm ε
      obtain ⟨C₃, hC₃⟩ : ∃ C₃, HasDerivAt Hdr C₃ 0 := by
        have ht : ∀ a' j', ∃ d', HasDerivAt (fun ε => entropyTerm (qf (Q ε) a' j') -
            if a' = a ∧ j' = j ∧ qf P a j = 0 then entropyTerm ε else 0) d' 0 := fun a' j' => by
          by_cases hs : a' = a ∧ j' = j ∧ qf P a j = 0
          · rcases hs with ⟨rfl, rfl, hzj⟩
            have hjn : j' ≠ j₀ := fun he => by linarith [he ▸ hcA_pos hp0]
            refine ⟨0, (hasDerivAt_const (0 : ℝ) 0).congr_of_eventuallyEq (Eventually.of_forall
              fun ε => by simp [Q, hca, hzj, hjn])⟩
          · refine ⟨_, (vf (qf P a' j') _ ?_).congr_of_eventuallyEq
              (Eventually.of_forall fun ε => by
                dsimp only; rw [if_neg hs, sub_zero]
                exact congrArg entropyTerm (hca ε a' j'))⟩
            by_cases ha : a' = a; swap; · exact Or.inr (by simp [ha])
            subst ha; by_cases h1 : j' = j
            · subst h1; exact Or.inl (lt_of_le_of_ne (xg hP a' j')
                fun h => hs ⟨rfl, rfl, h.symm⟩)
            by_cases h2 : j' = j₀; · exact Or.inl (h2 ▸ hcA_pos hp0)
            exact Or.inr (by simp [h1, h2])
        choose d0 hd0 using ht 0; choose d1 hd1 using ht 1
        refine ⟨_, (HasDerivAt.fun_sum fun j' (_ : j' ∈ Finset.univ) =>
          ((hd0 j').add (hd1 j')).sub
          ((vf (qk P j') ((if j' = j then 1 else 0) - (if j' = j₀ then 1 else 0))
            (Or.inl (hcp j'))).congr_of_eventuallyEq (Eventually.of_forall fun ε =>
              congrArg entropyTerm (hcl ε j')))).congr_of_eventuallyEq
          (Eventually.of_forall fun ε => ?_)⟩
        simp only [Hdr, qd, cc, Pi.add_apply, Pi.sub_apply, sum_sub_distrib]
        dsimp only [Q]
        have hs : ∀ a', (∑ j', if a' = a ∧ j' = j ∧ qf P a j = 0 then entropyTerm ε else 0) =
            if a' = a ∧ qf P a j = 0 then entropyTerm ε else 0 := fun a' =>
          (sum_eq_single j (fun _ _ h => if_neg fun g => h g.2.1)
            fun h => (h (Finset.mem_univ j)).elim).trans (by
            by_cases g : a' = a ∧ qf P a j = 0
            · rw [if_pos ⟨g.1, rfl, g.2⟩, if_pos g]
            · rw [if_neg fun k => g ⟨k.1, k.2.2⟩, if_neg g])
        simp only [sum_add_distrib, sum_sub_distrib, hs 0, hs 1]; by_cases hz : qf P a j = 0
        · rw [if_pos hz, one_mul]; fin_cases a
          · rw [if_pos ⟨rfl, hz⟩, if_neg fun g => one_ne_zero g.1]; ring
          · rw [if_neg fun g => zero_ne_one g.1, if_pos ⟨rfl, hz⟩]; ring
        · rw [if_neg hz, if_neg fun g => hz g.2, if_neg fun g => hz g.2]; ring
      let mhi := (1 + mu) / 2
      have hmhi : mu < mhi ∧ mhi < 1 := by dsimp only [mhi]; constructor <;> linarith [hmu.2]
      have hcc : 0 ≤ cc ∧ cc ≤ 1 := by
        dsimp only [cc]; split_ifs
        exacts [⟨zero_le_one, le_rfl⟩, ⟨le_rfl, zero_le_one⟩]
      have hHdr0 : Hdr 0 = qd P := by dsimp only [Hdr, Q]; rw [h0P, qt, mul_zero, sub_zero]
      let gsm (ε : ℝ) := MIr ε - halfEnvelopeSurface (qc (Q ε)) (Hdr ε)
      have hdg : HasDerivAt gsm (C₁ - (-lam * C₂ - mu * C₃)) 0 := hC₁.sub
        (wt hx hy hxy (congrArg qc h0P) hHdr0 hC₂ hC₃)
      have hg0 : gsm 0 = qp P := by dsimp only [gsm, MIr, Q, qp]; rw [hHdr0, h0P, qt, add_zero]
      let K := |C₁ - (-lam * C₂ - mu * C₃)| + 1
      have hmc : ContinuousAt (fun q : ℝ × ℝ => qv (halfCoordInv q.2) (halfCoordInv q.1))
          (qc P, qd P) := (zdp hβ hα (mul_comm α β ▸ hxy)).comp_of_eq
        (((vk hx).comp_of_eq continuousAt_fst rfl).prodMk
          ((vk hy).comp_of_eq continuousAt_snd rfl)) rfl
      obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.mp (Filter.inter_mem
        (zft.mem_nhds ⟨hx, hy, hxy⟩) (hmc.eventually (Iio_mem_nhds hmhi.1)))
      have htHd_t : Tendsto (fun ε => qd (Q ε)) (nhdsWithin 0 (Ioi 0)) (nhds (qd P)) := by
        simpa only [Hdr, sub_add_cancel, hHdr0, mul_zero, add_zero] using
          hC₃.continuousAt.continuousWithinAt.tendsto.add (zea.const_mul cc)
      have hev : ∀ᶠ ε in nhdsWithin (0 : ℝ) (Ioi 0), False := by
        filter_upwards [self_mem_nhdsWithin,
          nhdsWithin_le_nhds (Iio_mem_nhds (lt_min (lt_min (by norm_num : (0 : ℝ) < 1) hp0)
            (exp_pos (-(K / (1 - mhi) + 1))))),
          (tendsto_nhdsWithin_mono_left (fun x (hx : x ∈ Ioi (0 : ℝ)) => hx.ne')
            (hasDerivAt_iff_tendsto_slope.mp hdg)).eventually
            (Metric.ball_mem_nhds _ one_pos),
          nhdsWithin_le_nhds (hC₂.continuousAt.eventually (Metric.ball_mem_nhds (qc (Q 0)) hr)),
          nhdsWithin_le_nhds (hC₃.continuousAt.eventually (Metric.ball_mem_nhds (Hdr 0) hr)),
          htHd_t.eventually (Metric.ball_mem_nhds (qd P) hr)] with ε hε hlt hsl hbx hby1 hby2
        have hε1 : ε < 1 := hlt.trans_le ((min_le_left _ _).trans (min_le_left _ _))
        have hεp : ε ≤ P a i₀ j₀ := hlt.le.trans ((min_le_left _ _).trans (min_le_right _ _))
        have hεe : ε ≤ exp (-(K / (1 - mhi) + 1)) := hlt.le.trans (min_le_right _ _)
        change dist _ _ < _ at hsl hby1 hby2
        rw [Real.dist_eq, slope_def_field, sub_zero, hg0] at hsl
        rw [Real.dist_eq, hHdr0] at hby1; rw [Real.dist_eq] at hby2
        have hxc : |qc (Q ε) - qc P| < r := by
          simpa [Metric.mem_ball, Real.dist_eq, Q, h0P] using hbx
        have hgub : gsm ε - qp P ≤ K * ε := ((div_lt_iff₀ hε).mp (by
          rw [abs_lt] at hsl; dsimp [K]; linarith [le_abs_self (C₁ - (-lam * C₂ - mu * C₃))])).le
        have hsd : halfEnvelopeSurface (qc (Q ε)) (Hdr ε) -
            halfEnvelopeSurface (qc (Q ε)) (qd (Q ε)) ≤ mhi * entropyTerm ε := by
          have hep := jc hε hε1
          have hhe : qd (Q ε) = Hdr ε + cc * entropyTerm ε := by simp [Hdr]
          rcases eq_or_lt_of_le hcc.1 with h0c | hcp'
          · rw [hhe, ← h0c, zero_mul, add_zero, sub_self]
            exact mul_nonneg (by linarith [hmu.1, hmhi.1]) hep.le
          · have hly : Hdr ε < qd (Q ε) := by linarith [mul_pos hcp' hep]
            have hbox : ∀ v ∈ Icc (Hdr ε) (qd (Q ε)), (qc (Q ε), v) ∈ Metric.ball (qc P,
              qd P) r :=
              fun v hv => by
                rw [Metric.mem_ball, Prod.dist_eq]; refine max_lt hxc ?_
                rw [Real.dist_eq]; rw [abs_lt] at hby1 hby2 ⊢; constructor <;> linarith [hv.1, hv.2]
            obtain ⟨ξ, hξ, hs'⟩ := exists_hasDerivAt_eq_slope (halfEnvelopeSurface (qc (Q ε)))
              (fun v => -qv (halfCoordInv v) (halfCoordInv (qc (Q ε)))) hly
              (fun v hv => (jf (hball (hbox v hv)).1.1
                (hball (hbox v hv)).1.2.1 (hball (hbox v
                  hv)).1.2.2).continuousAt.continuousWithinAt)
              (fun v hv => jf (hball (hbox v ⟨hv.1.le, hv.2.le⟩)).1.1
                (hball (hbox v ⟨hv.1.le, hv.2.le⟩)).1.2.1 (hball (hbox v ⟨hv.1.le, hv.2.le⟩)).1.2.2)
            rw [eq_div_iff (sub_pos.mpr hly).ne', hhe, add_sub_cancel_left] at hs'
            have hmξ : qv (halfCoordInv ξ) (halfCoordInv (qc (Q ε))) < mhi :=
              (hball (hbox ξ ⟨hξ.1.le, hξ.2.le⟩)).2
            have he1 : halfEnvelopeSurface (qc (Q ε)) (Hdr ε) -
                halfEnvelopeSurface (qc (Q ε)) (qd (Q ε)) =
                qv (halfCoordInv ξ) (halfCoordInv (qc (Q ε))) * (cc * entropyTerm ε) := by
              rw [hhe]; linarith
            rw [he1]; exact (mul_le_mul_of_nonneg_right hmξ.le (mul_pos hcp' hep).le).trans
              (by linarith [mul_le_mul_of_nonneg_left hcc.2 (mul_pos (hmu.1.trans hmhi.1) hep).le])
        have hlog : log ε ≤ -(K / (1 - mhi) + 1) :=
          log_exp (-(K / (1 - mhi) + 1)) ▸ log_le_log hε hεe
        have h1m : 0 < 1 - mhi := sub_pos.mpr hmhi.2
        have helb : K * ε + (1 - mhi) * ε ≤ (1 - mhi) * entropyTerm ε := by
          have : (K / (1 - mhi) + 1) * ε ≤ entropyTerm ε := by
            unfold entropyTerm; linarith [mul_le_mul_of_nonneg_left hlog hε.le]
          have hm := mul_le_mul_of_nonneg_left this h1m.le
          rwa [← mul_assoc, mul_add, mul_div_cancel₀ K h1m.ne', mul_one, add_mul] at hm
        have hid : qp (Q ε) - qp P = (gsm ε - qp P) +
          (halfEnvelopeSurface (qc (Q ε)) (Hdr ε) -
            halfEnvelopeSurface (qc (Q ε)) (qd (Q ε))) - entropyTerm ε := by
          dsimp [qp, gsm, MIr]; ring
        linarith [hmin _ (hht ε hε.le hεp), mul_pos h1m hε]
      exact (hev.and self_mem_nhdsWithin).exists.elim fun _ h => h.1
  let Kval (a : Fin 2) (i : Fin M) (j : Fin N) : ℝ := log (qb P i j / (qg P i * qk P j)) -
      lam * log (qa P a i / qg P i) - mu * log (qf P a j / qk P j)
  have hcmp : ∀ a i i₀ j j₀, 0 < P a i₀ j₀ → 0 < qa P a i → 0 < qf P a j →
      Kval a i₀ j₀ ≤ Kval a i j := fun a i i₀ j j₀ hp0 hri hcj => by
    rcases zbs hP a i i₀ j j₀ with ⟨h0P, hht, hra, hca, hce, hrw, hcl⟩
    have hdMI : HasDerivAt (fun ε => qm (zi P a i i₀ j j₀ ε))
        (log (qb P i j / (qg P i * qk P j)) -
          log (qb P i₀ j₀ / (qg P i₀ * qk P j₀))) 0 := by
      have hd := ((kp (qg P) i i₀ (hrp i) (hrp i₀)).add
        (kp (qk P) j j₀ (hcp j) (hcp j₀))).sub
        (kp (fun pq : Fin M × Fin N => qb P pq.1 pq.2) (i, j) (i₀, j₀)
          (hcell_pos i j) (hcell_pos i₀ j₀))
      refine (hd.congr_of_eventuallyEq (Eventually.of_forall fun ε => ?_)).congr_deriv ?_
      · unfold qm mutualInfo shannonEntropy
        change ((∑ k, entropyTerm (qg _ k)) + ∑ k, entropyTerm (qk _ k)) - _ = _
        refine congrArg₂ Sub.sub (congrArg₂ Add.add
          (sum_congr rfl fun k _ => congrArg _ (hrw ε k))
          (sum_congr rfl fun k _ => congrArg _ (hcl ε k)))
          (sum_congr rfl fun pq _ => congrArg _ ((hce ε pq.1 pq.2).trans (by simp [Prod.ext_iff])))
      · rw [log_div (hcell_pos i j).ne' (mul_pos (hrp i) (hcp j)).ne',
          log_mul (hrp i).ne' (hcp j).ne',
          log_div (hcell_pos i₀ j₀).ne' (mul_pos (hrp i₀) (hcp j₀)).ne',
          log_mul (hrp i₀).ne' (hcp j₀).ne']; ring
    have hdH : ∀ {A B : ℕ} (Q : Fin 2 → Fin A → Fin B → ℝ) (r r₀ : Fin A) (c c₀ : Fin B),
        0 < qa Q a r → 0 < qa Q a r₀ → 0 < qg Q r → 0 < qg Q r₀ →
        (∀ ε a' k, qa (zi Q a r r₀ c c₀ ε) a' k = qa Q a' k +
          (if a' = a then (if k = r then 1 else 0) - (if k = r₀ then (1 : ℝ) else 0) else 0) * ε) →
        (∀ ε k, qg (zi Q a r r₀ c c₀ ε) k = qg Q k +
          ((if k = r then 1 else 0) - (if k = r₀ then (1 : ℝ) else 0)) * ε) →
        HasDerivAt (fun ε => qc (zi Q a r r₀ c c₀ ε))
          (log (qa Q a r₀ / qg Q r₀) - log (qa Q a r / qg Q r)) 0 :=
      fun Q r r₀ c c₀ h1 h2 u1 u2 era erw => by
        refine ((((kp (qa Q a) r r₀ h1 h2).add
          (hasDerivAt_const 0 (∑ k, entropyTerm (qa Q (1 - a) k)))).sub
          (kp (qg Q) r r₀ u1 u2)).congr_of_eventuallyEq
          (Eventually.of_forall fun ε => ?_)).congr_deriv ?_
        · unfold qc; simp only [sum_sub_distrib, sum_add_distrib]
          simp_rw [era, erw]; fin_cases a <;> simp [add_comm]
        · rw [log_div h2.ne' u2.ne', log_div h1.ne' u1.ne']; ring
    have hdGap : HasDerivAt (fun ε => qp (zi P a i i₀ j j₀ ε))
        (Kval a i j - Kval a i₀ j₀) 0 :=
      (hdMI.sub (wt (Y := fun ε => qd (zi P a i i₀ j j₀ ε))
        hx hy hxy (congrArg qc h0P) (congrArg qd h0P)
        (hdH P i i₀ j j₀ hri (hrA_pos hp0) (hrp i) (hrp i₀) hra hrw)
        ((hdH (qo P) j j₀ i i₀ hcj (hcA_pos hp0) (hcp j) (hcp j₀)
          (fun ε a' k => by simpa only [qf, qa, zi, qo, and_comm] using hca ε a' k)
          (fun ε k => by simpa only [qk, qg, qb, zi, qo, and_comm] using hcl ε k)
          ).congr_of_eventuallyEq (Eventually.of_forall fun ε => by
            unfold qd qc qf qa qk qg qb zi qo
            simp only [and_comm])))).congr_deriv
        (by dsimp only [Kval, lam, mu, α, β]
            have hqa : ∀ k, qa (qo P) a k = qf P a k := fun _ => rfl
            have hqg : ∀ k, qg (qo P) k = qk P k := fun _ => rfl
            simp only [hqa, hqg, div_eq_mul_inv, mul_inv]; ring)
    by_contra hlt
    have hev : ∀ᶠ ε in nhdsWithin (0 : ℝ) (Ioi 0), False := by
      filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iio_mem_nhds hp0),
        (tendsto_nhdsWithin_mono_left (fun x (hx : x ∈ Ioi (0 : ℝ)) => hx.ne')
          (hasDerivAt_iff_tendsto_slope.mp hdGap)).eventually
          (Iio_mem_nhds (sub_neg.mpr (lt_of_not_ge hlt)))]
        with ε hε hεp hsl
      rw [slope_def_field, sub_zero, h0P, div_lt_iff₀ hε, zero_mul] at hsl
      linarith [hmin _ (hht ε hε.le hεp.le)]
    exact (hev.and self_mem_nhdsWithin).exists.elim fun _ h => h.1
  choose ia ja hpa using hex_pos; let D (a : Fin 2) : ℝ := exp (Kval a (ia a) (ja a))
  have hKeq : ∀ {a i j}, 0 < P a i j → Kval a (ia a) (ja a) = Kval a i j := fun hp =>
    le_antisymm (hcmp _ _ _ _ _ (hpa _) (hrA_pos hp) (hcA_pos hp))
      (hcmp _ _ _ _ _ hp (hrA_pos (hpa _)) (hcA_pos (hpa _)))
  have hkkt : ∀ a i j, D a * (qa P a i / qg P i) ^ lam * (qf P a j / qk P j) ^ mu ≤
      qb P i j / (qg P i * qk P j) ∧ (0 < P a i j →
      D a * (qa P a i / qg P i) ^ lam * (qf P a j / qk P j) ^ mu =
        qb P i j / (qg P i * qk P j)) := fun a i j => by
    have hcv : 0 < qa P a i → 0 < qf P a j → exp (Kval a i j) * (qa P a i / qg P i) ^ lam *
        (qf P a j / qk P j) ^ mu = qb P i j / (qg P i * qk P j) := fun h1 h2 => by
      rw [rpow_def_of_pos (div_pos h1 (hrp i)), rpow_def_of_pos (div_pos h2 (hcp j)),
        ← exp_add, ← exp_add, show Kval a i j + _ + _ = log (qb P i j / (qg P i * qk P j)) by
          dsimp only [Kval]; ring, exp_log (div_pos (hcell_pos i j) (mul_pos (hrp i) (hcp j)))]
    refine ⟨?_, fun hp => by dsimp [D]; rw [hKeq hp]; exact hcv (hrA_pos hp) (hcA_pos hp)⟩
    have hnn : 0 ≤ qb P i j / (qg P i * qk P j) :=
      div_nonneg (hcell_pos i j).le (mul_pos (hrp i) (hcp j)).le
    rcases eq_or_lt_of_le (xc hP a i) with h0 | h1
    · rw [← h0, zero_div, zero_rpow hlam.1.ne', mul_zero, zero_mul]; exact hnn
    rcases eq_or_lt_of_le (xg hP a j) with h0 | h2
    · rw [← h0, zero_div, zero_rpow hmu.1.ne', mul_zero]; exact hnn
    rw [← hcv h1 h2]; exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      (exp_le_exp.mpr (hcmp a i (ia a) j (ja a) (hpa a) h1 h2))
      (rpow_nonneg (div_nonneg h1.le (hrp i).le) _))
      (rpow_nonneg (div_nonneg h2.le (hcp j).le) _)
  have hKKT : zp P lam mu D := ⟨exp_pos _, exp_pos _, fun i j => by
      rw [show 1 - qe P i = qa P 0 i / qg P i by
            unfold qe; rw [sub_div' (hrp i).ne', one_mul, zl,
              add_sub_cancel_right],
          show 1 - qh P j = qf P 0 j / qk P j by
            unfold qh; rw [sub_div' (hcp j).ne', one_mul, zn,
              add_sub_cancel_right]]
      exact hkkt 0 i j, hkkt 1⟩
  have hlag : (1 / 2 : ℝ) * log (D 0 * D 1) = qm P + lam * qc P + mu * qd P := by
    have hlhs : (1 / 2 : ℝ) * log (D 0 * D 1) = ∑ a, ∑ i, ∑ j, P a i j * Kval a i j := by
      have hpt : ∀ a i j, P a i j * Kval a i j = P a i j * log (D a) := fun a i j => by
        rcases eq_or_lt_of_le (hP.1 a i j) with h0 | hp
        · rw [← h0, zero_mul, zero_mul]
        · dsimp only [D]; rw [log_exp, hKeq hp]
      simp_rw [hpt, ← sum_mul, hP.2]; rw [Fin.sum_univ_two, log_mul hKKT.1.ne' hKKT.2.1.ne']; ring
    have hsH : ∀ {A B : ℕ} {Q : Fin 2 → Fin A → Fin B → ℝ}, qn Q → (∀ k, 0 < qg Q k) →
        (∑ a, ∑ k, qa Q a k * (-log (qa Q a k / qg Q k))) = qc Q :=
      fun {A B Q} hQ hu => by
        rw [Fin.sum_univ_two, ← sum_add_distrib]; refine sum_congr rfl fun k _ => ?_
        have ht : ∀ a, qa Q a k * (-log (qa Q a k / qg Q k)) =
            entropyTerm (qa Q a k) + qa Q a k * log (qg Q k) := fun a => by
          rcases eq_or_lt_of_le (xc hQ a k) with h0 | hp
          · rw [← h0, qt, zero_mul, zero_mul, add_zero]
          · unfold entropyTerm; rw [log_div hp.ne' (hu k).ne']; ring
        rw [ht 0, ht 1]; unfold entropyTerm; rw [zl Q k]; ring
    have sMI : (∑ a, ∑ i, ∑ j, P a i j * log (qb P i j / (qg P i * qk P j))) = qm P := by
      unfold qm; rw [ku (ws hP).1, Fintype.sum_prod_type, Fin.sum_univ_two, ← sum_add_distrib]
      exact sum_congr rfl fun i _ => by
        rw [← sum_add_distrib]; exact sum_congr rfl fun j _ => (add_mul _ _ _).symm
    have sHc : (∑ a, ∑ i, ∑ j, P a i j * (-log (qa P a i / qg P i))) = qc P := by
      simp_rw [← sum_mul]; exact hsH hP hrp
    have sHd : (∑ a, ∑ i, ∑ j, P a i j * (-log (qf P a j / qk P j))) = qd P := by
      rw [show (∑ a, ∑ i, ∑ j, P a i j * (-log (qf P a j / qk P j))) =
        ∑ a, ∑ j, qf P a j * (-log (qf P a j / qk P j)) from
        sum_congr rfl fun a _ => sum_comm.trans (sum_congr rfl fun j _ => (sum_mul _ _ _).symm)]
      exact hsH (zv hP) hcp
    rw [hlhs]; simp_rw [show ∀ a i j, P a i j * Kval a i j =
      P a i j * log (qb P i j / (qg P i * qk P j)) +
        lam * (P a i j * (-log (qa P a i / qg P i))) +
        mu * (P a i j * (-log (qf P a j / qk P j))) from fun _ _ _ => by dsimp [Kval]; ring,
      sum_add_distrib, ← mul_sum]; rw [sMI, sHc, sHd]
  have hlagW := zhc hα hβ hxy
  rw [zm ⟨hx.1.le, hx.2.le⟩, zm ⟨hy.1.le, hy.2.le⟩] at hlagW
  have h4p : 0 < 4 * qz (1 - lam) (1 - mu) ((2 * α - 1) / (2 * α)) ((2 * β - 1) / (2 * β)) := by
    have h2a : 0 < 2 * α := mul_pos two_pos (one_half_pos.trans hα.1)
    have h2b : 0 < 2 * β := mul_pos two_pos (one_half_pos.trans hβ.1)
    have hxW : (2 * α - 1) / (2 * α) ∈ Ioo 0 1 :=
      ⟨div_pos (by linarith [hα.1]) h2a, (div_lt_one h2a).mpr (sub_lt_self _ one_pos)⟩
    have hyW : (2 * β - 1) / (2 * β) ∈ Ioo 0 1 :=
      ⟨div_pos (by linarith [hβ.1]) h2b, (div_lt_one h2b).mpr (sub_lt_self _ one_pos)⟩
    refine mul_pos (by norm_num) (mul_pos (mul_pos (add_pos (rpow_pos_of_pos hxW.1 _) (mul_pos ?_
      (rpow_pos_of_pos hyW.1 _))) (rpow_pos_of_pos (sub_pos.mpr hxW.2) _))
      (rpow_pos_of_pos (sub_pos.mpr hyW.2) _))
    exact sub_pos.mpr (rpow_lt_one hxW.1.le hxW.2 (sub_pos.mpr hmu.2))
  refine ⟨hge2 hP hx.2, hge2 (zv hP) hy.2, hcell_pos, D, hKKT, ?_⟩
  have hle := (log_le_log_iff (mul_pos hKKT.1 hKKT.2.1) h4p).mp
    (by unfold qp halfEnvelopeSurface at hgap; linarith)
  linarith

private lemma zff {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hP : qn P) (hsr : xl P) {lam mu : ℝ}
    (hlam : 0 < lam) (hmu : 0 < mu) {D : Fin 2 → ℝ} (hK : zp P lam mu D) :
    (∀ i j₁ j₂, zr P i j₁ → zr P i j₂ → j₁ = j₂) ∧
    (∀ i₁ i₂ j, zr P i₁ j → zr P i₂ j → i₁ = i₂) ∧
    (∀ i i' j j', i ≤ i' → j ≤ j' → (i ≠ i' ∨ j ≠ j') → 0 < P 1 i j → P 0 i' j' = 0) := by
  rcases hsr with ⟨hrp, hcp, hsmR, hsmC⟩
  have hodd : ∀ {r u v : ℝ}, 0 < r → 0 < u → u ≤ v → v < 1 →
      (u / (1 - u)) ^ r ≤ (v / (1 - v)) ^ r ∧ (u < v → (u / (1 - u)) ^ r < (v / (1 - v)) ^ r) :=
    fun {r u v} hr hu huv hv => by
      have hs : u < v → (u / (1 - u)) ^ r < (v / (1 - v)) ^ r := fun h =>
        rpow_lt_rpow (div_pos hu (by linarith)).le
          ((div_lt_div_iff₀ (by linarith) (by linarith)).mpr (by linarith)) hr
      exact ⟨(eq_or_lt_of_le huv).elim (fun e => e ▸ le_rfl) fun h => (hs h).le, hs⟩
  have hprop : ∀ i i' j j', i ≤ i' → j ≤ j' → (i ≠ i' ∨ j ≠ j') →
      0 < P 1 i j → P 0 i' j' = 0 := fun i i' j j' hii hjj hne hp1 =>
    le_antisymm (le_of_not_gt fun hp0' => by
      have pr : 0 < qe P i := div_pos
        (hp1.trans_le (single_le_sum (fun k _ => hP.1 1 i k) (Finset.mem_univ j))) (hrp i)
      have pc : 0 < qh P j := div_pos
        (hp1.trans_le (single_le_sum (fun k _ => hP.1 1 k j) (Finset.mem_univ i))) (hcp j)
      have pr' : qe P i' < 1 := (div_lt_one (hrp i')).mpr (by
        rw [zl]; have : 0 < qa P 0 i' := hp0'.trans_le
          (single_le_sum (fun k _ => hP.1 0 i' k) (Finset.mem_univ j')); linarith)
      have pc' : qh P j' < 1 := (div_lt_one (hcp j')).mpr (by
        rw [zn]; have : 0 < qa (qo P) 0 j' := hp0'.trans_le
          (single_le_sum (fun k _ => hP.1 0 k j') (Finset.mem_univ i'))
        change 0 < qf P 0 j' at this; linarith)
      rcases hodd hlam pr (hsmR.monotone hii) pr' with ⟨rle, rlt⟩
      rcases hodd hmu pc (hsmC.monotone hjj) pc' with ⟨cle, clt⟩
      have rp : ∀ k, 0 < qe P k → qe P k < 1 →
          0 < (qe P k / (1 - qe P k)) ^ lam :=
        fun _ a b => rpow_pos_of_pos (div_pos a (sub_pos.mpr b)) _
      have cp : ∀ k, 0 < qh P k → qh P k < 1 →
          0 < (qh P k / (1 - qh P k)) ^ mu :=
        fun _ a b => rpow_pos_of_pos (div_pos a (sub_pos.mpr b)) _
      have hri := hsmR.monotone hii; have hcj := hsmC.monotone hjj
      have hst : (qe P i / (1 - qe P i)) ^ lam *
          (qh P j / (1 - qh P j)) ^ mu <
          (qe P i' / (1 - qe P i')) ^ lam *
            (qh P j' / (1 - qh P j')) ^ mu :=
        hne.elim (fun h => (mul_lt_mul_of_pos_right (rlt (hsmR (lt_of_le_of_ne hii h)))
            (cp j pc (hcj.trans_lt pc'))).trans_le (mul_le_mul_of_nonneg_left cle
            (rp i' (pr.trans_le hri) pr').le))
          fun h => (mul_le_mul_of_nonneg_right rle (cp j pc (hcj.trans_lt pc')).le).trans_lt
            (mul_lt_mul_of_pos_left (clt (hsmC (lt_of_le_of_ne hjj h)))
              (rp i' (pr.trans_le hri) pr'))
      have h1 : D 0 / D 1 ≤ (qe P i / (1 - qe P i)) ^ lam *
          (qh P j / (1 - qh P j)) ^ mu := by
        rw [div_rpow pr.le (by linarith), div_rpow pc.le (by linarith),
          div_mul_div_comm, div_le_div_iff₀ hK.2.1
            (mul_pos (rpow_pos_of_pos (by linarith) _) (rpow_pos_of_pos (by linarith) _))]
        linarith [(hK.2.2.1 i j).1, (hK.2.2.2 i j).2 hp1]
      have h2 : (qe P i' / (1 - qe P i')) ^ lam *
          (qh P j' / (1 - qh P j')) ^ mu ≤ D 0 / D 1 := by
        rw [div_rpow (by linarith) (by linarith), div_rpow (by linarith) (by linarith),
          div_mul_div_comm, div_le_div_iff₀ (mul_pos (rpow_pos_of_pos (by linarith) _)
            (rpow_pos_of_pos (by linarith) _)) hK.2.1]
        linarith [(hK.2.2.2 i' j').1, (hK.2.2.1 i' j').2 hp0']
      linarith) (hP.1 0 i' j')
  exact ⟨fun i j₁ j₂ m1 m2 => (lt_trichotomy j₁ j₂).elim
      (fun h => by linarith [hprop i i j₁ j₂ le_rfl h.le (Or.inr h.ne) m1.2, m2.1])
      (Or.rec id fun h => by linarith [hprop i i j₂ j₁ le_rfl h.le (Or.inr h.ne) m2.2, m1.1]),
    fun i₁ i₂ j m1 m2 => (lt_trichotomy i₁ i₂).elim
      (fun h => by linarith [hprop i₁ i₂ j j h.le le_rfl (Or.inl h.ne) m1.2, m2.1])
      (Or.rec id fun h => by linarith [hprop i₂ i₁ j j h.le le_rfl (Or.inl h.ne) m2.2, m1.1]),
    hprop⟩

private lemma jk (a₀ a₁ b₀ b₁ : ℝ) : (∀ t, 0 < a₀ + t * b₀ → 0 < a₁ + t * b₁ →
      HasDerivAt (fun s => entropyTerm (a₀ + s * b₀) + entropyTerm (a₁ + s * b₁) -
        entropyTerm ((a₀ + a₁) + s * (b₀ + b₁)))
        ((-log (a₀ + t * b₀) - 1) * b₀ + (-log (a₁ + t * b₁) - 1) * b₁ -
          (-log ((a₀ + a₁) + t * (b₀ + b₁)) - 1) * (b₀ + b₁)) t) ∧
    (0 < a₀ → 0 < a₁ → HasDerivAt (fun t => (-log (a₀ + t * b₀) - 1) * b₀ +
        (-log (a₁ + t * b₁) - 1) * b₁ - (-log ((a₀ + a₁) + t * (b₀ + b₁)) - 1) * (b₀ + b₁))
      (-((a₀ * b₁ - a₁ * b₀) ^ 2 / (a₀ * a₁ * (a₀ + a₁)))) 0) := by
  have lin : ∀ c d t : ℝ, HasDerivAt (fun s => c + s * d) d t := fun c d t =>
    (((hasDerivAt_id t).mul_const d).const_add c).congr_deriv (one_mul d)
  have hl : ∀ c d : ℝ, 0 < c → HasDerivAt (fun t => (-log (c + t * d) - 1) * d)
      (-(c⁻¹ * d) * d) 0 := fun c d hc => by
    have hd := (hasDerivAt_log (show c + (0 : ℝ) * d ≠ 0 by simpa using hc.ne')).comp 0 (lin c d 0)
    exact ((hd.neg.sub (hasDerivAt_const (0 : ℝ) (1 : ℝ))).mul_const d).congr_deriv (by simp)
  have hc : ∀ (c d t : ℝ), 0 < c + t * d →
      HasDerivAt (fun s => entropyTerm (c + s * d)) ((-log (c + t * d) - 1) * d) t :=
    fun c d t h => by simpa only [Function.comp_def] using (xk h).comp t (lin c d t)
  exact ⟨fun t h0 h1 => ((hc a₀ b₀ t h0).add (hc a₁ b₁ t h1)).sub
      (hc (a₀ + a₁) (b₀ + b₁) t (by linarith)),
    fun h0 h1 => (((hl a₀ b₀ h0).add (hl a₁ b₁ h1)).sub (hl _ _ (add_pos h0 h1))).congr_deriv
      (by have := h0.ne'; have := h1.ne'; have := (add_pos h0 h1).ne'; field_simp; ring)⟩

private lemma zhh {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hP : qn P) (hsr : xl P)
    (hmin : ∀ Q : Fin 2 → Fin M → Fin N → ℝ, qn Q → qp P ≤ qp Q)
    (hx : qc P ∈ Ioo 0 (log 2)) (hy : qd P ∈ Ioo 0 (log 2))
    (hxy : halfCoordInv (qd P) * halfCoordInv (qc P) < 1 / 2) (hM2 : 2 ≤ M)
    (hrow_uniq : ∀ i j₁ j₂, zr P i j₁ → zr P i j₂ → j₁ = j₂)
    (h4 : 4 ≤ M + (Finset.univ.filter fun ij : Fin M × Fin N =>
        0 < P 0 ij.1 ij.2 ∧ 0 < P 1 ij.1 ij.2).card) :
    ∃ ξ : Fin M → ℝ, (∃ i, ξ i ≠ 0) ∧ (∀ t : ℝ, (∀ i, 0 ≤ 1 + t * ξ i) →
        qn (fun a i j => (1 + t * ξ i) * P a i j) ∧
        qc (fun a i j => (1 + t * ξ i) * P a i j) = qc P ∧
        qd (fun a i j => (1 + t * ξ i) * P a i j) = qd P ∧
        (∀ j, qk (fun a i j => (1 + t * ξ i) * P a i j) j = qk P j) ∧
        (∀ j, qh (fun a i j => (1 + t * ξ i) * P a i j) j = qh P j)) ∧
      ∃ c₁ : ℝ, ∀ t : ℝ, (∀ i, 0 ≤ 1 + t * ξ i) →
        qm (fun a i j => (1 + t * ξ i) * P a i j) = qm P + c₁ * t := by
  rcases hsr with ⟨hrp, hcp, _, _⟩
  let Smix := Finset.univ.filter fun ij : Fin M × Fin N => 0 < P 0 ij.1 ij.2 ∧ 0 < P 1 ij.1 ij.2
  obtain ⟨Ξ, Zm, hZs, hli⟩ : ∃ (Ξ : Fin 4 → Fin M → ℝ) (Zm : Fin 4 → Fin M → Fin N → ℝ),
      (∀ r i j, Zm r i j ≠ 0 → zr P i j) ∧ ∀ v : Fin 4 → ℝ, (∃ r, v r ≠ 0) →
        (∃ i, (∑ r, v r * Ξ r i) ≠ 0) ∨ ∃ i j, (∑ r, v r * Zm r i j) ≠ 0 := by
    let eΞ (r : Fin 4) (i : Fin M) : ℝ := if r.1 = i.1 then 1 else 0
    have hΞ : ∀ (v : Fin 4 → ℝ) (r : Fin 4) (hr : r.1 < M), (∑ s, v s * eΞ s ⟨r.1, hr⟩) = v r :=
      fun v r hr => by
        rw [sum_eq_single r (fun s _ h => by simp [eΞ, Fin.val_ne_of_ne h]) (fun h => (h
          (Finset.mem_univ r)).elim)]
        simp [eΞ]
    by_cases hM4 : 4 ≤ M
    · exact ⟨eΞ, 0, fun _ _ _ h => (h rfl).elim, fun v ⟨r, hr⟩ =>
        Or.inl ⟨⟨r.1, by omega⟩, by rwa [hΞ v r (by omega)]⟩⟩
    by_cases hM3 : M = 3
    · obtain ⟨p, hp⟩ := card_pos.mp (show 0 < Smix.card by dsimp [Smix]; omega)
      refine ⟨eΞ, fun r i j => if r = 3 ∧ (i, j) = p then 1 else 0,
        fun r i j h => by
          by_cases g : r = 3 ∧ (i, j) = p
          · rcases p with ⟨_, _⟩; rcases Prod.mk.inj g.2 with ⟨rfl, rfl⟩; exact (mem_filter.mp hp).2
          · simp [g] at h,
        fun v ⟨r, hr⟩ => ?_⟩
      by_cases h3 : r.1 < 3
      · exact Or.inl ⟨⟨r.1, by omega⟩, by rwa [hΞ v r (by omega)]⟩
      · obtain rfl : r = 3 := Fin.ext (by omega)
        exact Or.inr ⟨p.1, p.2, by simpa [Fin.sum_univ_four] using hr⟩
    · obtain ⟨p₁, hp₁, p₂, hp₂, hne⟩ := one_lt_card.mp (show 1 < Smix.card by dsimp [Smix]; omega)
      refine ⟨eΞ, fun r i j => (if r = 2 ∧ (i, j) = p₁ then 1 else 0) +
          if r = 3 ∧ (i, j) = p₂ then 1 else 0,
        fun r i j h => by
          by_cases g1 : r = 2 ∧ (i, j) = p₁
          · rcases p₁ with ⟨_, _⟩; rcases Prod.mk.inj g1.2 with ⟨rfl, rfl⟩
            exact (mem_filter.mp hp₁).2
          by_cases g2 : r = 3 ∧ (i, j) = p₂
          · rcases p₂ with ⟨_, _⟩; rcases Prod.mk.inj g2.2 with ⟨rfl, rfl⟩
            exact (mem_filter.mp hp₂).2
          simp [g1, g2] at h,
        fun v ⟨r, hr⟩ => ?_⟩
      fin_cases r
      · exact Or.inl ⟨⟨0, by omega⟩, by simpa using (hΞ v 0 (by omega)).symm ▸ hr⟩
      · exact Or.inl ⟨⟨1, by omega⟩, by simpa using (hΞ v 1 (by omega)).symm ▸ hr⟩
      · exact Or.inr ⟨p₁.1, p₁.2, by simpa [Fin.sum_univ_four, hne] using hr⟩
      · exact Or.inr ⟨p₂.1, p₂.2, by simpa [Fin.sum_univ_four, Ne.symm hne] using hr⟩
  obtain ⟨v, hvnz, hL1, hL2, hL3⟩ := zhq (fun r => ∑ i, qg P i * Ξ r i)
    (fun r => (∑ i, qa P 1 i * Ξ r i) + ∑ i, ∑ j, Zm r i j)
    (fun r => (∑ i, qg P i * binaryEntropy (qe P i) * Ξ r i) +
      ∑ i, log ((1 - qe P i) / qe P i) * ∑ j, Zm r i j)
  let ξ (i : Fin M) : ℝ := ∑ r, v r * Ξ r i
  let σ (i : Fin M) (j : Fin N) : ℝ := ∑ r, v r * Zm r i j; let sr (i : Fin M) : ℝ := ∑ j, σ i j
  have hσm : ∀ i j, σ i j ≠ 0 → zr P i j := fun i j h => by_contra fun hn =>
    h (sum_eq_zero fun r _ => by rw [by_contra fun g => hn (hZs r i j g), mul_zero])
  have hsrp : ∀ i, sr i ≠ 0 → 0 < qa P 0 i ∧ 0 < qa P 1 i := fun i h => by
    obtain ⟨j, _, hj⟩ := exists_ne_zero_of_sum_ne_zero h; rcases hσm i j hj with ⟨a, b⟩
    exact ⟨a.trans_le (single_le_sum (fun k _ => hP.1 0 i k) (Finset.mem_univ j)),
      b.trans_le (single_le_sum (fun k _ => hP.1 1 i k) (Finset.mem_univ j))⟩
  have hswap1 : ∀ f : Fin M → ℝ, (∑ i, f i * ξ i) = ∑ r, (∑ i, f i * Ξ r i) * v r := fun f => by
    simp_rw [ξ, mul_sum]; rw [sum_comm]
    exact sum_congr rfl fun r _ => by
      rw [sum_mul]; exact sum_congr rfl fun i _ => by ring
  have hswap2 : ∀ g : Fin M → ℝ, (∑ i, g i * sr i) = ∑ r, (∑ i, g i * ∑ j, Zm r i j) * v r :=
    fun g => by
      simp_rw [sr, σ, mul_sum]; rw [sum_congr rfl fun _ _ => sum_comm, sum_comm]
      exact sum_congr rfl fun r _ => by
        simp_rw [sum_mul]; exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have heq1 : (∑ i, qg P i * ξ i) = 0 := (hswap1 _).trans hL1
  have heq2 : (∑ i, qa P 1 i * ξ i) + ∑ i, sr i = 0 := by
    have := hswap2 fun _ => 1; simp only [one_mul] at this
    rw [hswap1, this, ← sum_add_distrib]; simpa only [add_mul] using hL2
  have heq3 : (∑ i, qg P i * binaryEntropy (qe P i) * ξ i) +
      ∑ i, log ((1 - qe P i) / qe P i) * sr i = 0 := by
    rw [hswap1, hswap2, ← sum_add_distrib]; simpa only [add_mul] using hL3
  let Pt (t : ℝ) (a : Fin 2) (i : Fin M) (j : Fin N) : ℝ :=
    (1 + t * ξ i) * P a i j + t * if a = 1 then σ i j else -σ i j
  have h0P : Pt 0 = P := by ext; simp [Pt]
  have hct : ∀ t i j, qb (Pt t) i j = (1 + t * ξ i) * qb P i j :=
    fun _ _ _ => by unfold qb Pt; simp; ring
  have hrt : ∀ t i, qg (Pt t) i = (1 + t * ξ i) * qg P i :=
    fun _ _ => by unfold qg; simp_rw [hct, ← mul_sum]
  have hra0 : ∀ t i, qa (Pt t) 0 i = (1 + t * ξ i) * qa P 0 i - t * sr i :=
    fun _ _ => by unfold qa Pt sr; simp [sum_add_distrib, ← mul_sum]; ring
  have hra1 : ∀ t i, qa (Pt t) 1 i = (1 + t * ξ i) * qa P 1 i + t * sr i :=
    fun _ _ => by unfold qa Pt sr; simp [sum_add_distrib, ← mul_sum]
  let dv (j : Fin N) := ∑ i, qb P i j * ξ i
  let dc0 (j : Fin N) := (∑ i, P 0 i j * ξ i) - ∑ i, σ i j
  let dc1 (j : Fin N) := (∑ i, P 1 i j * ξ i) + ∑ i, σ i j
  have hdv : ∀ j, dc0 j + dc1 j = dv j := fun _ => by
    simp only [dc0, dc1, dv, qb, add_mul, sum_add_distrib]; ring
  have hco : ∀ t j, qk (Pt t) j = qk P j + t * dv j := fun _ _ => by
    unfold qk; simp_rw [hct, add_mul, one_mul, sum_add_distrib, mul_assoc, ← mul_sum]
    simp_rw [mul_comm (ξ _)]; rfl
  have hca0 : ∀ t j, qf (Pt t) 0 j = qf P 0 j + t * dc0 j := fun _ _ => by
    unfold qf Pt dc0; simp only [zero_ne_one, ↓reduceIte, add_mul, one_mul, mul_neg,
      sum_add_distrib, sum_neg_distrib, mul_assoc, mul_comm (ξ _),
      ← mul_sum, mul_sub]; ring
  have hca1 : ∀ t j, qf (Pt t) 1 j = qf P 1 j + t * dc1 j := fun _ _ => by
    unfold qf Pt dc1; simp only [↓reduceIte, add_mul, one_mul, sum_add_distrib,
      mul_assoc, mul_comm (ξ _), ← mul_sum, mul_add]; ring
  have hPtc : ∀ a i j, Continuous (fun t => Pt t a i j) := fun _ _ _ => by fun_prop
  have hpos_ev : ∀ {f : ℝ → ℝ}, Continuous f → 0 < f 0 → ∀ᶠ t in nhds (0 : ℝ), 0 < f t :=
    fun hf h0 => hf.continuousAt.eventually (Ioi_mem_nhds h0)
  have hht_ev : ∀ᶠ t in nhds (0 : ℝ), qn (Pt t) := by
    refine (eventually_all.mpr fun a => eventually_all.mpr fun i => eventually_all.mpr fun j =>
      (eq_or_lt_of_le (hP.1 a i j)).elim (fun h0 => Eventually.of_forall fun t => by
          have hs0 : σ i j = 0 := by_contra fun h => by
            rcases hσm i j h with ⟨p0, p1⟩; fin_cases a <;>
              dsimp only [Fin.zero_eta, Fin.mk_one, Fin.isValue] at h0 <;> linarith
          simp [Pt, ← h0, hs0])
        (fun hp => (hpos_ev (hPtc a i j) (by simpa [h0P])).mono fun _ => le_of_lt)).mono
      fun t hnn => ⟨hnn, fun a => ?_⟩
    change (∑ i, qa (Pt t) a i) = 1 / 2
    have hs0 : (∑ i, qa P 0 i * ξ i) + ∑ i, qa P 1 i * ξ i = 0 := by
      simpa only [← sum_add_distrib, ← add_mul, ← zl] using heq1
    have hmul : ∀ b, (∑ i, (1 + t * ξ i) * qa P b i) = 1 / 2 + t * ∑ i, qa P b i * ξ i :=
      fun b => by
        rw [show (∑ i, (1 + t * ξ i) * qa P b i) =
          (∑ i, qa P b i) + t * ∑ i, qa P b i * ξ i by
            rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun _ _ => by ring]
        exact congrArg (· + _) (hP.2 b)
    fin_cases a
    · dsimp only [Fin.zero_eta, Fin.isValue]; rw [show (∑ i, qa (Pt t) 0 i) = _ from
        sum_congr rfl fun i _ => hra0 t i, sum_sub_distrib, ← mul_sum, hmul 0]
      have e1 := congrArg (t * ·) hs0; have e2 := congrArg (t * ·) heq2
      simp only [mul_add, mul_zero] at e1 e2; change _ = (1 / 2 : ℝ); linarith
    · dsimp only [Fin.mk_one, Fin.isValue]; rw [show (∑ i, qa (Pt t) 1 i) = _ from
        sum_congr rfl fun i _ => hra1 t i, sum_add_distrib, ← mul_sum, hmul 1]
      have e2 := congrArg (t * ·) heq2
      simp only [mul_add, mul_zero] at e2; change _ = (1 / 2 : ℝ); linarith
  have hceta : ∀ {f : ℝ → ℝ}, Continuous f → (∀ᶠ t in nhds (0 : ℝ), 0 ≤ f t) →
      ContinuousAt (fun t => entropyTerm (f t)) 0 := fun {f} hf hnn =>
    (eq_or_lt_of_le hnn.self_of_nhds).elim
      (fun h0 => by
        change Tendsto (entropyTerm ∘ f) (nhds 0) (nhds (entropyTerm (f 0)))
        rw [← h0]
        exact (xn 0 (Set.mem_Ici.mpr le_rfl)).tendsto.comp
          (tendsto_nhdsWithin_iff.mpr ⟨by
            have ht0 : Tendsto f (nhds 0) (nhds (f 0)) := hf.continuousAt
            rwa [← h0] at ht0, hnn⟩))
      (fun hp => (xk hp).continuousAt.comp hf.continuousAt)
  have hHc_c : ContinuousAt (fun t => qc (Pt t)) 0 := tendsto_finsetSum _ fun i _ =>
    ((hceta (by simp_rw [hra0]; fun_prop) (hht_ev.mono fun _ h => xc h 0 i)).add
      (hceta (by simp_rw [hra1]; fun_prop) (hht_ev.mono fun _ h => xc h 1 i))).sub
      (hceta (by simp_rw [hrt]; fun_prop) (hht_ev.mono fun _ h => xj h i))
  have hHd_c : ContinuousAt (fun t => qd (Pt t)) 0 := tendsto_finsetSum _ fun j _ =>
    ((hceta (by simp_rw [hca0]; fun_prop) (hht_ev.mono fun _ h => xg h 0 j)).add
      (hceta (by simp_rw [hca1]; fun_prop) (hht_ev.mono fun _ h => xg h 1 j))).sub
      (hceta (by simp_rw [hco]; fun_prop) (hht_ev.mono fun _ h => kd h j))
  obtain ⟨δ₀, hδ₀, Hnb⟩ := Metric.mem_nhds_iff.mp (hht_ev.and
    ((eventually_all.mpr fun i => hpos_ev (f := fun t => 1 + t * ξ i) (by fun_prop)
      (by simp)).and
    ((eventually_all.mpr fun i => show ∀ᶠ t in nhds (0 : ℝ),
        sr i ≠ 0 → 0 < qa (Pt t) 0 i ∧ 0 < qa (Pt t) 1 i by
      by_cases hs : sr i = 0; · exact Eventually.of_forall fun _ h => (h hs).elim
      exact ((hpos_ev (f := fun t => qa (Pt t) 0 i) (by simp_rw [hra0]; fun_prop)
          (by rw [h0P]; exact (hsrp i hs).1)).and
        (hpos_ev (f := fun t => qa (Pt t) 1 i) (by simp_rw [hra1]; fun_prop)
          (by rw [h0P]; exact (hsrp i hs).2))).mono fun _ h _ => h).and
    ((eventually_all.mpr fun a => eventually_all.mpr fun j => show ∀ᶠ t in nhds (0 : ℝ),
        0 < qf P a j → 0 < qf (Pt t) a j by
      by_cases hp : 0 < qf P a j
      · exact (hpos_ev (continuous_finsetSum _ fun i _ => hPtc a i j)
          (show 0 < qf (Pt 0) a j by rw [h0P]; exact hp)).mono fun _ h _ => h
      · exact Eventually.of_forall fun _ h => (hp h).elim).and
    ((eventually_all.mpr fun j => hpos_ev (f := fun t => qk (Pt t) j)
      (by simp_rw [hco]; fun_prop) (by rw [h0P]; exact hcp j)).and
    ((hHc_c.prodMk hHd_c).eventually (show _ ∈ nhds (qc (Pt 0), qd (Pt 0)) by
      rw [h0P]; exact zft.mem_nhds ⟨hx, hy, hxy⟩)))))))
  have hb0 : ∀ {t}, |t| < δ₀ → t ∈ Metric.ball (0 : ℝ) δ₀ :=
    fun h => by rwa [Metric.mem_ball, Real.dist_eq, sub_zero]
  let rMI (i : Fin M) := entropyTerm (qg P i) - ∑ j, entropyTerm (qb P i j)
  have hMI_sp : ∀ t, (∀ i, 0 ≤ 1 + t * ξ i) →
      (∑ i, entropyTerm (qg (Pt t) i)) - ∑ ij : Fin M × Fin N,
        entropyTerm (qb (Pt t) ij.1 ij.2) =
      (∑ i, rMI i) + (∑ i, rMI i * ξ i) * t := fun t hnn => by
    rw [Fintype.sum_prod_type, ← sum_sub_distrib]
    have hpt : ∀ i, entropyTerm (qg (Pt t) i) - (∑ j, entropyTerm (qb (Pt t) i j)) =
        rMI i + rMI i * ξ i * t := fun i => by
      simp_rw [hrt, hct, zy (hnn i) (hrp i).le, fun j =>
        zy (hnn i) (xr hP i j),
        sum_add_distrib, ← mul_sum, ← sum_mul]
      change _ - (_ + qg P i * _) = _; dsimp [rMI]; ring
    simp_rw [hpt, sum_add_distrib, ← sum_mul]
  let dMI (t : ℝ) := (∑ i, rMI i * ξ i) + ∑ j, (-log (qk (Pt t) j) - 1) * dv j
  have hdMI : ∀ t, |t| < δ₀ → HasDerivAt (fun s => qm (Pt s)) (dMI t) t := fun t ht => by
    have hlin : HasDerivAt (fun s => (∑ i, rMI i) + (∑ i, rMI i * ξ i) * s)
        (∑ i, rMI i * ξ i) t :=
      (((hasDerivAt_id' t).const_mul (∑ i, rMI i * ξ i)).const_add _).congr_deriv (mul_one _)
    have hjs : ∀ j, HasDerivAt (fun s => entropyTerm (qk (Pt s) j))
        ((-log (qk (Pt t) j) - 1) * dv j) t := fun j => by
      have hl : HasDerivAt (fun s => qk P j + s * dv j) (dv j) t :=
        (((hasDerivAt_id' t).mul_const (dv j)).const_add (qk P j)).congr_deriv (one_mul _)
      have hc := (xk (hco t j ▸ (Hnb (hb0 ht)).2.2.2.2.1 j)).comp t hl
      simpa only [Function.comp_def, ← hco] using hc
    refine (hlin.add (HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) =>
      hjs j)).congr_of_eventuallyEq ?_
    filter_upwards [Metric.isOpen_ball.mem_nhds (hb0 ht)] with s hs
    have := hMI_sp s fun i => ((Hnb hs).2.1 i).le; unfold qm mutualInfo shannonEntropy
    simp only [Pi.add_apply]
    change (∑ i, entropyTerm (qg (Pt s) i)) + (∑ j, entropyTerm (qk (Pt s) j)) - _ = _
    linarith
  have hddMI : HasDerivAt dMI (-(∑ j, dv j ^ 2 / qk P j)) 0 := by
    have hjs : ∀ j, HasDerivAt (fun s => (-log (qk (Pt s) j) - 1) * dv j)
        (-(dv j ^ 2 / qk P j)) 0 := fun j => by
      have hl : HasDerivAt (fun s => qk P j + s * dv j) (dv j) 0 :=
        (((hasDerivAt_id' (0 : ℝ)).mul_const (dv j)).const_add (qk P j)).congr_deriv (one_mul _)
      have hg := (hasDerivAt_log (show qk P j + (0 : ℝ) * dv j ≠ 0 by
        simpa using (hcp j).ne')).comp (0 : ℝ) hl
      have hm := (hg.neg.sub_const (1 : ℝ)).mul_const (dv j)
      simp only [Function.comp_def, ← hco] at hm
      exact hm.congr_deriv (by rw [h0P]; ring)
    simpa only [sum_neg_distrib] using
      (HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) => hjs j).const_add (∑ i, rMI i * ξ i)
  let dX (t : ℝ) := ∑ i, if sr i = 0 then qg P i * binaryEntropy (qe P i) * ξ i
    else (-log (qa (Pt t) 0 i) - 1) * (qa P 0 i * ξ i - sr i) +
      (-log (qa (Pt t) 1 i) - 1) * (qa P 1 i * ξ i + sr i) -
      (-log (qg (Pt t) i) - 1) * (qg P i * ξ i)
  have hdX0 : dX 0 = 0 := by
    refine Eq.trans ?_ heq3
    simp only [dX, ← sum_add_distrib]; refine sum_congr rfl fun i _ => ?_
    by_cases hs : sr i = 0; · simp [hs]
    rcases hsrp i hs with ⟨p0, p1⟩
    have hbi := je p0.le p1.le; rw [← zl P i] at hbi
    rw [if_neg hs, h0P,
      show (1 - qe P i) / qe P i = qa P 0 i / qa P 1 i by
        unfold qe; have := zl P i; have := (hrp i).ne'; have := p1.ne'
        field_simp; linarith, log_div p0.ne' p1.ne']
    unfold qe; rw [hbi]
    unfold entropyTerm; rw [zl P i]; ring
  have hrow_lin : ∀ i, (∀ s, qa (Pt s) 0 i = qa P 0 i + s * (qa P 0 i * ξ i - sr i)) ∧
      (∀ s, qa (Pt s) 1 i = qa P 1 i + s * (qa P 1 i * ξ i + sr i)) ∧
      (∀ s, qg (Pt s) i = (qa P 0 i + qa P 1 i) +
        s * ((qa P 0 i * ξ i - sr i) + (qa P 1 i * ξ i + sr i))) ∧
      (qa P 0 i * ξ i - sr i) + (qa P 1 i * ξ i + sr i) = qg P i * ξ i :=
    fun i => ⟨fun s => by rw [hra0]; ring, fun s => by rw [hra1]; ring,
      fun s => by rw [hrt, zl]; ring, by rw [zl]; ring⟩
  have hrow_sc : ∀ s i, sr i = 0 → 0 ≤ 1 + s * ξ i →
      entropyTerm (qa (Pt s) 0 i) + entropyTerm (qa (Pt s) 1 i) -
        entropyTerm (qg (Pt s) i) = (1 + s * ξ i) * (qg P i *
          binaryEntropy (qe P i)) :=
    fun s i hs h1 => by
      have e := je (xc hP 0 i) (xc hP 1 i); rw [← zl P i] at e
      rw [hra0, hra1, hrt, hs, mul_zero, sub_zero, add_zero, zy h1 (xc hP 0 i),
        zy h1 (xc hP 1 i), zy h1 (hrp i).le]
      change _ = (1 + s * ξ i) * (qg P i * binaryEntropy (qa P 1 i / qg P i))
      rw [e]; linear_combination -entropyTerm (1 + s * ξ i) * zl P i
  have hdHc : ∀ t, |t| < δ₀ → HasDerivAt (fun s => qc (Pt s)) (dX t) t := fun t ht =>
    HasDerivAt.fun_sum fun i _ => by
      by_cases hs : sr i = 0
      · rw [if_pos hs]
        have hl : HasDerivAt (fun s => (1 + s * ξ i) * (qg P i * binaryEntropy (qe P i)))
            (qg P i * binaryEntropy (qe P i) * ξ i) t :=
          ((((hasDerivAt_id t).mul_const (ξ i)).const_add (1 : ℝ)).mul_const _).congr_deriv
            (by ring)
        exact hl.congr_of_eventuallyEq (by
          filter_upwards [Metric.isOpen_ball.mem_nhds (hb0 ht)] with s hsb
          exact hrow_sc s i hs ((Hnb hsb).2.1 i).le)
      · rw [if_neg hs]; rcases (Hnb (hb0 ht)).2.2.1 i hs with ⟨p0, p1⟩
        rcases hrow_lin i with ⟨e0, e1, er, eb⟩; simp_rw [e0, e1, er, ← eb]
        exact (jk _ _ _ _).1 t (e0 t ▸ p0) (e1 t ▸ p1)
  let ddX := -(∑ i, if sr i = 0 then 0
    else (qg P i * sr i) ^ 2 / (qa P 0 i * qa P 1 i * qg P i))
  have hddX : HasDerivAt dX ddX 0 := by
    have his : ∀ i, HasDerivAt (fun t => if sr i = 0 then qg P i * binaryEntropy (qe P i) * ξ i
        else (-log (qa (Pt t) 0 i) - 1) * (qa P 0 i * ξ i - sr i) +
          (-log (qa (Pt t) 1 i) - 1) * (qa P 1 i * ξ i + sr i) -
          (-log (qg (Pt t) i) - 1) * (qg P i * ξ i))
        (-(if sr i = 0 then 0 else
          (qg P i * sr i) ^ 2 / (qa P 0 i * qa P 1 i * qg P i))) 0 := fun i => by
      by_cases hs : sr i = 0; · simp only [hs, ↓reduceIte, neg_zero]; exact hasDerivAt_const 0 _
      simp only [hs, ↓reduceIte]; rcases hsrp i hs with ⟨p0, p1⟩
      rcases hrow_lin i with ⟨e0, e1, er, eb⟩; simp_rw [e0, e1, er, ← eb]
      exact ((jk _ _ _ _).2 p0 p1).congr_deriv (by rw [zl]; congr 2; ring)
    simpa only [ddX, sum_neg_distrib] using
      HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => his i
  let dY (t : ℝ) := ∑ j, if 0 < qf P 0 j ∧ 0 < qf P 1 j then
    (-log (qf (Pt t) 0 j) - 1) * dc0 j + (-log (qf (Pt t) 1 j) - 1) * dc1 j -
      (-log (qk (Pt t) j) - 1) * dv j else 0
  have hdHd : ∀ t, |t| < δ₀ → HasDerivAt (fun s => qd (Pt s)) (dY t) t := fun t ht =>
    HasDerivAt.fun_sum fun j _ => by
      by_cases hc : 0 < qf P 0 j ∧ 0 < qf P 1 j
      · rw [if_pos hc]
        have ec : ∀ s, qk (Pt s) j = (qf P 0 j + qf P 1 j) + s * (dc0 j + dc1 j) :=
          fun s => by rw [hco, zn, hdv]
        simp_rw [hca0, hca1, ec, ← hdv j]
        exact (jk _ _ _ _).1 t
          (hca0 t j ▸ (Hnb (hb0 ht)).2.2.2.1 0 j hc.1) (hca1 t j ▸ (Hnb (hb0 ht)).2.2.2.1 1 j hc.2)
      · rw [if_neg hc]; refine (hasDerivAt_const t 0).congr_of_eventuallyEq (Eventually.of_forall
          fun s => ?_)
        obtain ⟨a, hza⟩ : ∃ a, qf P a j = 0 := by
          rcases eq_or_lt_of_le (xg hP 0 j) with h0 | p0
          · exact ⟨0, h0.symm⟩
          · exact ⟨1, le_antisymm (le_of_not_gt fun p1 => hc ⟨p0, p1⟩) (xg hP 1 j)⟩
        have hz : qf (Pt s) a j = 0 := sum_eq_zero fun i _ => by
          have pz := (sum_eq_zero_iff_of_nonneg fun k _ => hP.1 a k j).mp hza i (Finset.mem_univ i)
          have sz : σ i j = 0 := by_contra fun g => by
            rcases hσm i j g with ⟨_, _⟩
            fin_cases a <;> dsimp only [Fin.zero_eta, Fin.mk_one, Fin.isValue] at pz <;> linarith
          simp [Pt, pz, sz]
        dsimp only; rw [zn]; fin_cases a <;>
          simp only [Fin.zero_eta, Fin.mk_one, Fin.isValue] at hz <;> simp [hz, qt]
  let ddY := -(∑ j, if 0 < qf P 0 j ∧ 0 < qf P 1 j then
    (qf P 0 j * dc1 j - qf P 1 j * dc0 j) ^ 2 / (qf P 0 j * qf P 1 j *
      qk P j) else 0)
  have hddY : HasDerivAt dY ddY 0 := by
    have hjs : ∀ j, HasDerivAt (fun t => if 0 < qf P 0 j ∧ 0 < qf P 1 j then
        (-log (qf (Pt t) 0 j) - 1) * dc0 j + (-log (qf (Pt t) 1 j) - 1) * dc1 j -
          (-log (qk (Pt t) j) - 1) * dv j else 0)
        (-(if 0 < qf P 0 j ∧ 0 < qf P 1 j then
          (qf P 0 j * dc1 j - qf P 1 j * dc0 j) ^ 2 /
            (qf P 0 j * qf P 1 j * qk P j) else 0)) 0 := fun j => by
      by_cases hc : 0 < qf P 0 j ∧ 0 < qf P 1 j
      · simp only [hc, and_self, ↓reduceIte]
        have ec : ∀ s, qk (Pt s) j = (qf P 0 j + qf P 1 j) + s * (dc0 j + dc1 j) :=
          fun s => by rw [hco, zn, hdv]
        simp_rw [hca0, hca1, ec, ← hdv j]; rw [zn]; exact (jk _ _ _ _).2 hc.1 hc.2
      · simp only [hc, ↓reduceIte, neg_zero]; exact hasDerivAt_const 0 0
    simpa only [ddY, sum_neg_distrib] using
      HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) => hjs j
  let dGap (t : ℝ) := dMI t - (-qy (halfCoordInv (qd (Pt t))) (halfCoordInv (qc (Pt t))) *
    dX t - qv (halfCoordInv (qd (Pt t))) (halfCoordInv (qc (Pt t))) * dY t)
  have hdGap : ∀ t, |t| < δ₀ → HasDerivAt (fun s => qp (Pt s)) (dGap t) t := fun t ht => by
    rcases (Hnb (hb0 ht)).2.2.2.2.2 with ⟨ox, oy, oxy⟩
    exact (hdMI t ht).sub (wt ox oy oxy rfl rfl (hdHc t ht) (hdHd t ht))
  have h0lt : |(0 : ℝ)| < δ₀ := by simpa using hδ₀
  have hlmin : IsLocalMin (fun s => qp (Pt s)) 0 := by
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hδ₀] with t ht; rw [h0P]; exact hmin _ (Hnb ht).1
  have hdG0 : dGap 0 = 0 := hlmin.hasDerivAt_eq_zero (hdGap 0 h0lt)
  let α := halfCoordInv (qd P); let β := halfCoordInv (qc P)
  have hlam := va (qx hy) (qx hx) hxy
  have hmu := kt (qx hy) (qx hx) hxy
  let d2G := -(∑ j, dv j ^ 2 / qk P j) + qy α β * ddX + qv α β * ddY -
    vm α β * dY 0 ^ 2
  have hddG : HasDerivAt dGap d2G 0 := (hddMI.sub (zgc hx hy hxy
    (by rw [h0P]) (by rw [h0P]) hdX0 (by simpa only [hdX0] using hdHc 0 h0lt)
      (hdHd 0 h0lt) hddX hddY)).congr_deriv
    (by dsimp [d2G, α, β]; ring)
  have hd2 : 0 ≤ d2G := le_of_not_gt fun hneg => by
    obtain ⟨δ₁, hδ₁, H1⟩ := Metric.mem_nhdsWithin_iff.mp
      ((tendsto_nhdsWithin_mono_left (fun x (hx : x ∈ Ioi (0 : ℝ)) => hx.ne')
        (hasDerivAt_iff_tendsto_slope.mp hddG)).eventually (Iio_mem_nhds hneg))
    have hev : ∀ᶠ t in nhdsWithin (0 : ℝ) (Ioi 0), False := by
      filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iio_mem_nhds (lt_min hδ₀ hδ₁)),
        nhdsWithin_le_nhds hlmin] with t ht (htd : t < min δ₀ δ₁) hge
      obtain ⟨c, hc, hsl⟩ := exists_hasDerivAt_eq_slope (fun s => qp (Pt s)) dGap ht
        (fun s hs => (hdGap s (by rw [abs_of_nonneg hs.1]; linarith [hs.2,
          (lt_min_iff.mp htd).1])).continuousAt.continuousWithinAt)
        (fun s hs => hdGap s (by rw [abs_of_pos hs.1]; linarith [hs.2, (lt_min_iff.mp htd).1]))
      have hsc : slope dGap 0 c < 0 := H1 ⟨by
        rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos hc.1]
        linarith [hc.2, (lt_min_iff.mp htd).2], hc.1⟩
      rw [slope_def_field, sub_zero, hdG0, div_lt_iff₀ hc.1, zero_mul] at hsc
      rw [sub_zero, eq_div_iff ht.ne'] at hsl
      linarith [mul_neg_of_neg_of_pos hsc ht, (hge : qp (Pt 0) ≤ qp (Pt t))]
    exact (hev.and self_mem_nhdsWithin).exists.elim fun _ h => h.1
  have hs1 : 0 ≤ ∑ j, dv j ^ 2 / qk P j := sum_nonneg fun j _ =>
    div_nonneg (sq_nonneg _) (hcp j).le
  have hs2p : 0 ≤ ∑ i, if sr i = 0 then 0
      else (qg P i * sr i) ^ 2 / (qa P 0 i * qa P 1 i * qg P i) := sum_nonneg fun i _ => by
    split_ifs with hs; · exact le_rfl
    rcases hsrp i hs with ⟨_, _⟩; have := hrp i; positivity
  have hs2 : 0 ≤ -ddX := by dsimp only [ddX]; rwa [neg_neg]
  have hs3p : 0 ≤ ∑ j, if 0 < qf P 0 j ∧ 0 < qf P 1 j
      then (qf P 0 j * dc1 j - qf P 1 j * dc0 j) ^ 2 / (qf P 0 j * qf P 1 j * qk P j)
      else 0 := sum_nonneg fun j _ => by
    split_ifs with hc; · rcases hc with ⟨_, _⟩; have := hcp j; positivity
    exact le_rfl
  have hs3 : 0 ≤ -ddY := by dsimp only [ddY]; rwa [neg_neg]
  have hs4 : 0 ≤ vm α β * dY 0 ^ 2 := mul_nonneg
    (zbr (qx hy) (qx hx) hxy).le (sq_nonneg _)
  have hdv0 : ∀ j, dv j = 0 := fun j => sq_eq_zero_iff.mp ((div_eq_zero_iff.mp
    ((sum_eq_zero_iff_of_nonneg fun k _ => div_nonneg (sq_nonneg _) (hcp k).le).mp
      (le_antisymm (by
        dsimp [d2G] at hd2; linarith [mul_nonneg hlam.1.le hs2, mul_nonneg hmu.1.le hs3]) hs1)
      j (Finset.mem_univ j))).resolve_right (hcp j).ne')
  have hsr0 : ∀ i, sr i = 0 := fun i => by_contra fun hnz => by
    have h0 := (sum_eq_zero_iff_of_nonneg fun k _ => by
      split_ifs with hs; · exact le_rfl
      rcases hsrp k hs with ⟨_, _⟩; have := hrp k; positivity).mp
      (le_antisymm (nonpos_of_mul_nonpos_right (by
        dsimp [d2G, ddX] at hd2; linarith [mul_nonneg hmu.1.le hs3, hs1]) hlam.1) hs2p)
      i (Finset.mem_univ i)
    rw [if_neg hnz] at h0; rcases hsrp i hnz with ⟨p0, p1⟩
    exact hnz ((mul_eq_zero.mp (sq_eq_zero_iff.mp ((div_eq_zero_iff.mp h0).resolve_right
      (mul_pos (mul_pos p0 p1) (hrp i)).ne'))).resolve_left (hrp i).ne')
  have hσ0 : ∀ i j, σ i j = 0 := fun i j => by_contra fun hnz => hnz (by
    have h := hsr0 i; dsimp [sr] at h
    rwa [sum_eq_single j (fun k _ hk => by_contra fun g => hk (hrow_uniq i k j (hσm i k g)
      (hσm i j hnz))) (fun g => (g (Finset.mem_univ j)).elim)] at h)
  have hdc1 : ∀ j, dc1 j = 0 := fun j => by
    by_cases hc : 0 < qf P 0 j ∧ 0 < qf P 1 j
    · have h0 := (sum_eq_zero_iff_of_nonneg fun k _ => by
        split_ifs with g; · rcases g with ⟨_, _⟩; have := hcp k; positivity
        exact le_rfl).mp (le_antisymm (nonpos_of_mul_nonpos_right
          (by dsimp [d2G, ddY] at hd2; linarith [mul_nonneg hlam.1.le hs2, hs1])
          hmu.1) hs3p) j (Finset.mem_univ j)
      rw [if_pos hc] at h0
      have hn := sq_eq_zero_iff.mp ((div_eq_zero_iff.mp h0).resolve_right
        (mul_pos (mul_pos hc.1 hc.2) (hcp j)).ne')
      exact (mul_eq_zero.mp (show qk P j * dc1 j = 0 by
        linear_combination hn + qf P 1 j * hdv j + qf P 1 j * hdv0 j + dc1 j * zn P j)
        ).resolve_left (hcp j).ne'
    · rcases eq_or_lt_of_le (xg hP 1 j) with h1 | p1
      · simp [dc1, hσ0, (sum_eq_zero_iff_of_nonneg fun i _ => hP.1 1 i j).mp h1.symm]
      · have h0 := le_antisymm (le_of_not_gt fun p0 => hc ⟨p0, p1⟩) (xg hP 0 j)
        have : dc0 j = 0 := by simp [dc0, hσ0, (sum_eq_zero_iff_of_nonneg fun i _ =>
          hP.1 0 i j).mp h0]
        linarith [hdv j, hdv0 j]
  have hPte : ∀ t, Pt t = fun a i j => (1 + t * ξ i) * P a i j := fun _ => by ext; simp [Pt, hσ0]
  have hco0 : ∀ t j, qk (Pt t) j = qk P j := fun t j => by rw [hco, hdv0, mul_zero, add_zero]
  have hca0' : ∀ t j, qf (Pt t) 0 j = qf P 0 j := fun t j => by
    rw [hca0, show dc0 j = 0 by linarith [hdv j, hdv0 j, hdc1 j], mul_zero, add_zero]
  have hca1' : ∀ t j, qf (Pt t) 1 j = qf P 1 j := fun t j => by
    rw [hca1, hdc1, mul_zero, add_zero]
  refine ⟨ξ, (hli v hvnz).resolve_right fun ⟨i, j, h⟩ => h (hσ0 i j), fun t hnn => ?_,
    ∑ i, rMI i * ξ i, fun t hnn => ?_⟩
  · rw [← hPte t]
    refine ⟨⟨fun a i j => by rw [hPte]; exact mul_nonneg (hnn i) (hP.1 a i j), fun a => by
        rw [sum_comm]; change (∑ j, qf (Pt t) a j) = 1 / 2
        fin_cases a <;> [simp_rw [Fin.zero_eta, hca0']; simp_rw [Fin.mk_one, hca1']] <;>
          (unfold qf; rw [sum_comm]; exact hP.2 _)⟩, ?_,
      by unfold qd; simp_rw [hca0', hca1', hco0], hco0 t,
      fun j => by simp only [qh, hca1', hco0]⟩
    unfold qc; simp_rw [fun i => hrow_sc t i (hsr0 i) (hnn i), add_mul, one_mul,
      sum_add_distrib, mul_assoc, mul_comm (ξ _), ← mul_sum,
      show (∑ i, qg P i * binaryEntropy (qe P i) * ξ i) = 0 by simpa [hsr0] using heq3,
      mul_zero, add_zero]; exact (kh hP).symm
  · rw [← hPte t]; have h1 := hMI_sp t hnn; have h0 := hMI_sp 0 fun _ => by simp
    rw [h0P] at h0; unfold qm mutualInfo shannonEntropy at *
    change (∑ i, entropyTerm (qg (Pt t) i)) + (∑ j, entropyTerm (qk (Pt t) j)) - _ =
      ((∑ i, entropyTerm (qg P i)) + (∑ j, entropyTerm (qk P j)) - _) + _
    simp_rw [hco0]; linarith

private lemma zib {M : ℕ} {u ξ : Fin M → ℝ}
    (hu : ∀ i, 0 < u i) (hsum : (∑ i, u i * ξ i) = 0) (hnz : ∃ i, ξ i ≠ 0) :
    (∃ t₁ > 0, (∀ i, 0 ≤ 1 + t₁ * ξ i) ∧ ∃ i₁, 1 + t₁ * ξ i₁ = 0) ∧
    (∃ t₂ < 0, (∀ i, 0 ≤ 1 + t₂ * ξ i) ∧ ∃ i₂, 1 + t₂ * ξ i₂ = 0) := by
  have hside : ∀ {η : Fin M → ℝ}, (∑ i, u i * η i) = 0 → (∃ i, η i ≠ 0) →
      ∃ t > 0, (∀ i, 0 ≤ 1 + t * η i) ∧ ∃ i₀, 1 + t * η i₀ = 0 := by
    intro η hs ⟨k, hk⟩
    have hneg : (Finset.univ.filter (fun i => η i < 0)).Nonempty := by
      by_contra hemp
      rw [Finset.not_nonempty_iff_eq_empty] at hemp
      have hnn : ∀ i, 0 ≤ η i := fun i => le_of_not_gt fun hl =>
        Finset.notMem_empty i (hemp ▸ mem_filter.mpr ⟨Finset.mem_univ i, hl⟩)
      have h0 := (sum_eq_zero_iff_of_nonneg fun i _ => mul_nonneg (hu i).le (hnn i)).mp
        hs k (Finset.mem_univ k)
      exact hk ((mul_eq_zero.mp h0).resolve_left (ne_of_gt (hu k)))
    obtain ⟨i₀, hi₀, hmin⟩ :=
      (Finset.univ.filter (fun i => η i < 0)).exists_min_image (fun i => 1 / (-η i)) hneg
    have hη0 : η i₀ < 0 := (mem_filter.mp hi₀).2
    refine ⟨1 / (-η i₀), div_pos one_pos (neg_pos.mpr hη0), fun i => ?_, i₀, ?_⟩
    · by_cases hi : η i < 0
      · have hle := hmin i (mem_filter.mpr ⟨Finset.mem_univ i, hi⟩)
        have hm := mul_le_mul_of_nonneg_right hle (neg_pos.mpr hi).le
        rw [one_div_mul_cancel (ne_of_gt (neg_pos.mpr hi))] at hm; linarith
      · exact add_nonneg zero_le_one
          (mul_nonneg (div_nonneg zero_le_one (neg_pos.mpr hη0).le) (le_of_not_gt hi))
    · have : η i₀ ≠ 0 := ne_of_lt hη0; field_simp; ring
  rcases hnz with ⟨k, hk⟩
  refine ⟨hside hsum ⟨k, hk⟩, ?_⟩
  obtain ⟨t, ht, hall, i₂, hi₂⟩ := hside (η := fun i => -ξ i)
    (by simpa [mul_neg, sum_neg_distrib] using hsum) ⟨k, neg_ne_zero.mpr hk⟩
  exact ⟨-t, neg_lt_zero.mpr ht, fun i => by simpa [neg_mul, mul_neg] using hall i,
    i₂, by simpa [neg_mul, mul_neg] using hi₂⟩

private noncomputable def vg (α β : ℝ) : Fin 2 → Fin 2 → Fin 2 → ℝ :=
  fun a i j => halfFourAtomPMF α β (a, 1 - a, i, j)

private noncomputable def vt (α β : ℝ) : Fin 2 → Fin 2 → Fin 2 → ℝ :=
  fun a i j => halfDualFourAtomPMF α β (a, 1 - a, 1 - i, 1 - j)

private lemma zs {u x r r' S : ℝ} (hu : 0 < u) (hx : 0 < x) (hs : r + r' = 1)
    (heq : u * x = u * x ^ r * S) : S = x ^ r' := by
  have hsp : x = x ^ r * x ^ r' := by rw [← rpow_add hx, hs, rpow_one]
  have h1 : u * x ^ r * x ^ r' = u * x ^ r * S := by rw [mul_assoc, ← hsp]; exact heq
  exact (mul_left_cancel₀ (ne_of_gt (mul_pos hu (rpow_pos_of_pos hx r))) h1).symm

private lemma zx {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) {i : Fin M}
    (hr : 0 < qg P i) : qa P 0 i = qg P i * (1 - qe P i) := by
  unfold qe; have := zl P i; have := ne_of_gt hr; field_simp; linarith

private lemma vd {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) {i : Fin M}
    (hr : 0 < qg P i) : qa P 1 i = qg P i * qe P i := by
  unfold qe; rw [mul_div_cancel₀ _ (ne_of_gt hr)]

private lemma wh {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} {lam mu : ℝ}
    {D : Fin 2 → ℝ} (hK : zp P lam mu D) : zp (qo P) mu lam D :=
  ⟨hK.1, hK.2.1, fun j i => by
      have h := hK.2.2.1 i j
      have e1 : qb P i j / (qg P i * qk P j) =
          qb P i j / (qk P j * qg P i) := by rw [mul_comm]
      have e2 : D 0 * (1 - qe P i) ^ lam * (1 - qh P j) ^ mu =
          D 0 * (1 - qh P j) ^ mu * (1 - qe P i) ^ lam := by ring
      exact ⟨e1 ▸ e2 ▸ h.1, fun hp => e1 ▸ e2 ▸ h.2 hp⟩,
    fun j i => by
      have h := hK.2.2.2 i j
      have e1 : qb P i j / (qg P i * qk P j) =
          qb P i j / (qk P j * qg P i) := by rw [mul_comm]
      have e2 : D 1 * qe P i ^ lam * qh P j ^ mu =
          D 1 * qh P j ^ mu * qe P i ^ lam := by ring
      exact ⟨e1 ▸ e2 ▸ h.1, fun hp => e1 ▸ e2 ▸ h.2 hp⟩⟩

private lemma jb {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} {lam mu : ℝ}
    {D : Fin 2 → ℝ} (hP : qn P) (hr : ∀ i, 0 < qg P i) (hc : ∀ j, 0 < qk P j)
    (smR : StrictMono (qe P)) (smC : StrictMono (qh P))
    (hK : zp P lam mu D) :
    let Q := zg Fin.revPerm Fin.revPerm (zq P)
    qn Q ∧ (∀ i, 0 < qg Q i) ∧ (∀ j, 0 < qk Q j) ∧
    StrictMono (qe Q) ∧ StrictMono (qh Q) ∧
    zp Q lam mu (fun a => D (1 - a)) := by
  let revM : Fin M ≃ Fin M := Fin.revPerm; let revN : Fin N ≃ Fin N := Fin.revPerm
  let Q := zg revM revN (zq P)
  have hcell : ∀ i j, qb Q i j = qb P (revM i) (revN j) := fun _ _ => add_comm _ _
  have hrQ : ∀ i, qg Q i = qg P (revM i) := fun i => by
    unfold qg; simp_rw [hcell]; exact Fintype.sum_equiv revN _ _ fun _ => rfl
  have hcQ : ∀ j, qk Q j = qk P (revN j) := fun j => by
    unfold qk; simp_rw [hcell]; exact Fintype.sum_equiv revM _ _ fun _ => rfl
  have hrp : ∀ i, qe Q i = 1 - qe P (revM i) := fun i => by
    change qa Q 1 i / qg Q i = _
    rw [hrQ i, show qa Q 1 i = qa P 0 (revM i) from Fintype.sum_equiv revN _ _ fun _ => rfl,
      zx P (hr _), mul_div_cancel_left₀ _ (hr _).ne']
  have hcp : ∀ j, qh Q j = 1 - qh P (revN j) := fun j => by
    change qf Q 1 j / qk Q j = _
    rw [hcQ j, show qf Q 1 j = qf P 0 (revN j) from Fintype.sum_equiv revM _ _ fun _ => rfl,
      show qf P 0 (revN j) = qk P (revN j) * (1 - qh P (revN j)) from
        zx (qo P) (hc _), mul_div_cancel_left₀ _ (hc _).ne']
  exact ⟨kr revM revN (zep hP),
    fun i => (hrQ i).symm ▸ hr _, fun j => (hcQ j).symm ▸ hc _,
    fun i₁ i₂ h => by rw [hrp, hrp]; exact sub_lt_sub_left (smR (Fin.rev_lt_rev.mpr h)) 1,
    fun j₁ j₂ h => by rw [hcp, hcp]; exact sub_lt_sub_left (smC (Fin.rev_lt_rev.mpr h)) 1,
    hK.2.1, hK.1,
    fun i j => by
      have h := hK.2.2.2 (revM i) (revN j); dsimp only
      rw [show (1 : Fin 2) - 0 = 1 from rfl, hrp, hcp, sub_sub_cancel, sub_sub_cancel,
        hcell, hrQ, hcQ]; exact h,
    fun i j => by
      have h := hK.2.2.1 (revM i) (revN j); dsimp only
      rw [show (1 : Fin 2) - 1 = 0 from rfl, hrp, hcp, hcell, hrQ, hcQ]; exact h⟩

private lemma zen {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} {g mu : ℝ}
    {D : Fin 2 → ℝ} (hP : qn P) (hr : ∀ i, 0 < qg P i) (hc : ∀ j, 0 < qk P j)
    (smR : StrictMono (qe P)) (hcpos : ∀ i j, 0 < qb P i j)
    (hpure : ∀ i j, (0 < P 0 i j ∧ P 1 i j = 0) ∨ (P 0 i j = 0 ∧ 0 < P 1 i j))
    (hg : 0 < g) (hK : zp P (1 - g) mu D) {i₁ i₂ : Fin M} (hlt : i₁ < i₂)
    (hset : ∀ j, P 1 i₁ j = 0 ↔ P 1 i₂ j = 0) : False := by
  have hpeq : ∀ k : Fin M, (1 - qe P k) ^ g =
      ∑ j, if P 1 k j = 0 then D 0 * qk P j * (1 - qh P j) ^ mu else 0 := fun k => by
    rcases eq_or_lt_of_le (sub_nonneg.mpr (xf hP k).2) with h1 | h1p
    · rw [← h1, zero_rpow (ne_of_gt hg)]
      have ha0 : qa P 0 k = 0 := by rw [zx P (hr k), ← h1, mul_zero]
      refine (sum_eq_zero fun j _ => if_neg fun hz => ?_).symm
      have z0 := (sum_eq_zero_iff_of_nonneg fun j' _ => hP.1 0 k j').mp ha0 j (Finset.mem_univ j)
      have := hcpos k j; unfold qb at this; linarith
    · refine (zs (hr k) h1p (sub_add_cancel 1 g) ?_).symm
      rw [← zx P (hr k), mul_sum]; unfold qa
      refine sum_congr rfl fun j _ => ?_
      rcases hpure k j with ⟨p0, z1⟩ | ⟨z0, p1⟩
      · have hk := (eq_div_iff (ne_of_gt (mul_pos (hr k) (hc j)))).mp ((hK.2.2.1 k j).2 p0)
        unfold qb at hk; rw [z1, add_zero] at hk; rw [if_pos z1, ← hk]; ring
      · rw [if_neg (ne_of_gt p1), z0, mul_zero]
  have heq : (1 - qe P i₁) ^ g = (1 - qe P i₂) ^ g := by
    rw [hpeq i₁, hpeq i₂]; refine sum_congr rfl fun j _ => ?_
    by_cases h : P 1 i₁ j = 0
    · rw [if_pos h, if_pos ((hset j).mp h)]
    · rw [if_neg h, if_neg fun h2 => h ((hset j).mpr h2)]
  linarith [rpow_lt_rpow (sub_nonneg.mpr (xf hP i₂).2) (sub_lt_sub_left (smR hlt) 1) hg]

private lemma vw {p r w X Y E0 E1 N0 D0 : ℝ} (hp : p ∈ Ioo 0 1) (hw : 0 < w)
    (hX : 0 < X) (hY : 0 < Y) (hE0 : 0 < E0) (hE1 : 0 < E1) (he0 : E0 / 2 = D0) (he1 : E1 / 2 = N0)
    (eX : E0 * w * (1 - p) ^ r = X) (eY : E1 * w * p ^ r = Y) :
    r * ql (1 - p) = log (N0 / D0) + log (X / Y) := by
  have hrat : ((1 - p) / p) ^ r = (N0 / D0) * (X / Y) := by
    rw [div_rpow (sub_pos.mpr hp.2).le hp.1.le, ← he1, ← he0, ← eX, ← eY]
    have := ne_of_gt hE0; have := ne_of_gt hE1; have := ne_of_gt hw
    have := ne_of_gt (rpow_pos_of_pos hp.1 r); field_simp
  have hlg := congrArg log hrat
  rw [log_rpow (div_pos (sub_pos.mpr hp.2) hp.1),
    log_mul (ne_of_gt (div_pos (by linarith) (by linarith))) (ne_of_gt (div_pos hX hY))] at hlg
  unfold ql; rwa [show 1 - (1 - p) = p by ring]

private lemma zec {g d x y : ℝ} {Q : Fin 2 → Fin 3 → Fin 2 → ℝ} {E : Fin 2 → ℝ}
    (hg : g ∈ Ioo 0 1) (hd : d ∈ Ioo 0 1) (hx : x ∈ Icc 0 1) (hy : y ∈ Icc 0 1)
    (hQ : qn Q) (hrQ : ∀ i, 0 < qg Q i) (hcQ : ∀ j, 0 < qk Q j)
    (smR : StrictMono (qe Q)) (smC : StrictMono (qh Q))
    (hcpos : ∀ i j, 0 < qb Q i j)
    (hpQ : ∀ i j, (0 < Q 0 i j ∧ Q 1 i j = 0) ∨ (Q 0 i j = 0 ∧ 0 < Q 1 i j))
    (hprQ : ∀ i i' j j', i ≤ i' → j ≤ j' → (i ≠ i' ∨ j ≠ j') → 0 < Q 1 i j → Q 0 i' j' = 0)
    (hKQ : zp Q (1 - g) (1 - d) E) (hpotQ : E 0 * E 1 / 4 ≤ qz g d x y) : False := by
  have hrt : ∀ i : Fin 3, (Q 1 i 0 = 0 ∧ Q 1 i 1 = 0 ∧ qe Q i = 0) ∨
      (0 < Q 0 i 0 ∧ Q 1 i 0 = 0 ∧ Q 0 i 1 = 0 ∧ 0 < Q 1 i 1 ∧ qe Q i ∈ Ioo 0 1) ∨
      (Q 0 i 0 = 0 ∧ Q 0 i 1 = 0 ∧ qe Q i = 1) := fun i => by
    rcases hpQ i 0 with ⟨a0, b0⟩ | ⟨a0, b0⟩
    · rcases hpQ i 1 with ⟨_, b1⟩ | ⟨a1, b1⟩
      · exact Or.inl ⟨b0, b1, by unfold qe qa; simp [Fin.sum_univ_two, b0, b1]⟩
      · exact Or.inr (Or.inl ⟨a0, b0, a1, b1,
          div_pos (by unfold qa; rw [Fin.sum_univ_two]; linarith) (hrQ i),
          (div_lt_one (hrQ i)).mpr (by
            rw [zl]; unfold qa; simp only [Fin.sum_univ_two]; linarith)⟩)
    · have c1 := hprQ i i 0 1 le_rfl (by omega) (Or.inr Fin.zero_ne_one) b0
      exact Or.inr (Or.inr ⟨a0, c1, (div_eq_one_iff_eq (ne_of_gt (hrQ i))).mpr (by
        rw [zl]; unfold qa; simp [Fin.sum_univ_two, a0, c1])⟩)
  have h01 := smR (by omega : (0 : Fin 3) < 1); have h12 := smR (by omega : (1 : Fin 3) < 2)
  have hno2 : ∀ k₁ k₂ : Fin 3, k₁ < k₂ → Q 1 k₁ 0 = 0 → 0 < Q 1 k₁ 1 →
      Q 1 k₂ 0 = 0 → 0 < Q 1 k₂ 1 → False := fun k₁ k₂ hlt z1 p1 z2 p2 =>
    zen hQ hrQ hcQ smR hcpos hpQ hg.1 hKQ hlt fun j => by
      fin_cases j <;> simp [z1, z2, ne_of_gt p1, ne_of_gt p2]
  rcases hrt 0 with hr0 | ⟨_, z0, _, p0, hp0⟩ | ⟨_, _, hp0⟩
  swap; · rcases hrt 1 with ⟨_, _, e⟩ | ⟨_, z1, _, p1, _⟩ | ⟨_, _, e⟩
          · linarith [hp0.1]
          · exact hno2 0 1 (by omega) z0 p0 z1 p1
          · have := smR (show (1 : Fin 3) < 2 by omega)
            linarith [(xf hQ 2).2]
  swap
  · have := smR (show (0 : Fin 3) < 1 by omega)
    linarith [(xf hQ 1).2]
  rcases hrt 2 with ⟨_, _, e2⟩ | ⟨_, z2, _, p2, hp2⟩ | hr2
  · linarith [hr0.2.2]
  · rcases hrt 1 with ⟨_, _, e⟩ | ⟨_, z1, _, p1, _⟩ | ⟨_, _, e⟩
    · linarith [hr0.2.2]
    · exact hno2 1 2 (by omega) z1 p1 z2 p2
    · linarith [hp2.2]
  · rcases hrt 1 with ⟨_, _, e⟩ | hr1 | ⟨_, _, e⟩
    · linarith [hr0.2.2]
    swap; · linarith [hr2.2.2]
    have hp00 : 0 < Q 0 0 0 := by have := hcpos 0 0; unfold qb at this; linarith [hr0.1]
    have hp01 : 0 < Q 0 0 1 := by have := hcpos 0 1; unfold qb at this; linarith [hr0.2.1]
    have hp20 : 0 < Q 1 2 0 := by have := hcpos 2 0; unfold qb at this; linarith [hr2.1]
    have hp21 : 0 < Q 1 2 1 := by have := hcpos 2 1; unfold qb at this; linarith [hr2.2.1]
    let s₂ := qh Q 0; let s₁ := qh Q 1; let t₁ := qe Q 1
    have hs₂ : s₂ ∈ Ioo 0 1 :=
      ⟨div_pos (by unfold qf; rw [Fin.sum_univ_three]; linarith) (hcQ 0),
       (div_lt_one (hcQ 0)).mpr (by
         rw [zn]; unfold qf; simp only [Fin.sum_univ_three]; linarith [hr1.1])⟩
    have hs₁ : s₁ ∈ Ioo 0 1 :=
      ⟨div_pos (by unfold qf; rw [Fin.sum_univ_three]; linarith [hr1.2.2.2.1]) (hcQ 1),
       (div_lt_one (hcQ 1)).mpr (by
         rw [zn]; unfold qf; simp only [Fin.sum_univ_three]; linarith)⟩
    have hs21 : s₂ < s₁ := smC Fin.zero_lt_one; have ht₁ : t₁ ∈ Ioo 0 1 := hr1.2.2.2.2
    let a : Fin 2 → ℝ := fun j => E 0 * qk Q j * (1 - qh Q j) ^ (1 - d)
    let b : Fin 2 → ℝ := fun j => E 1 * qk Q j * qh Q j ^ (1 - d)
    let A : Fin 3 → ℝ := fun i => E 0 * qg Q i * (1 - qe Q i) ^ (1 - g)
    let B : Fin 3 → ℝ := fun i => E 1 * qg Q i * qe Q i ^ (1 - g)
    have hE0ne := ne_of_gt hKQ.1; have hE1ne := ne_of_gt hKQ.2.1
    have hc0 : ∀ i j, 0 < Q 0 i j → Q 1 i j = 0 → Q 0 i j = (E 0)⁻¹ * (A i * a j) :=
      fun i j hp hz => by
        have hk := (eq_div_iff (ne_of_gt (mul_pos (hrQ i) (hcQ j)))).mp ((hKQ.2.2.1 i j).2 hp)
        unfold qb at hk; rw [hz, add_zero] at hk; dsimp only [A, a]; field_simp; linarith
    have hc1 : ∀ i j, 0 < Q 1 i j → Q 0 i j = 0 → Q 1 i j = (E 1)⁻¹ * (B i * b j) :=
      fun i j hp hz => by
        have hk := (eq_div_iff (ne_of_gt (mul_pos (hrQ i) (hcQ j)))).mp ((hKQ.2.2.2 i j).2 hp)
        unfold qb at hk; rw [hz, zero_add] at hk; dsimp only [B, b]; field_simp; linarith
    have ha0 : a 0 = (1 - t₁) ^ g :=
      zs (hrQ 1) (sub_pos.mpr ht₁.2) (sub_add_cancel _ _) (by
      have h := (zx Q (hrQ 1)).symm; unfold qa at h
      rw [Fin.sum_univ_two, hr1.2.2.1, add_zero, hc0 1 0 hr1.1 hr1.2.1] at h
      dsimp only [A, t₁] at h ⊢; rw [h]; have := hKQ.1.ne'; field_simp)
    have ha_s : a 0 + a 1 = 1 := mul_left_cancel₀ (ne_of_gt (hrQ 0)) (by
      have h := (zx Q (hrQ 0)).symm; rw [hr0.2.2, sub_zero, mul_one] at h
      unfold qa at h; rw [Fin.sum_univ_two, hc0 0 0 hp00 hr0.1, hc0 0 1 hp01 hr0.2.1] at h
      dsimp only [A] at h; rw [hr0.2.2, sub_zero, one_rpow, mul_one] at h
      field_simp at h; linarith)
    have hb1 : b 1 = t₁ ^ g := zs (hrQ 1) ht₁.1 (sub_add_cancel _ _) (by
      have h := (vd Q (hrQ 1)).symm; unfold qa at h
      rw [Fin.sum_univ_two, hr1.2.1, zero_add, hc1 1 1 hr1.2.2.2.1 hr1.2.2.1] at h
      dsimp only [B, t₁] at h ⊢; rw [h]; have := hKQ.2.1.ne'; field_simp)
    have hb_s : b 0 + b 1 = 1 := mul_left_cancel₀ (ne_of_gt (hrQ 2)) (by
      have h := (vd Q (hrQ 2)).symm; rw [hr2.2.2, mul_one] at h
      unfold qa at h; rw [Fin.sum_univ_two, hc1 2 0 hp20 hr2.1, hc1 2 1 hp21 hr2.2.1] at h
      dsimp only [B] at h; rw [hr2.2.2, one_rpow, mul_one] at h; field_simp at h; linarith)
    have hA0 : A 0 = (1 - s₁) ^ d :=
      zs (hcQ 1) (sub_pos.mpr hs₁.2) (sub_add_cancel _ _) (by
      have h := (zx (qo Q) (hcQ 1)).symm; change _ = ∑ i, Q 0 i 1 at h
      rw [Fin.sum_univ_three, hr1.2.2.1, hr2.2.1, add_zero, add_zero, hc0 0 1 hp01 hr0.2.1] at h
      dsimp only [a, s₁] at h ⊢; change qk Q 1 * (1 - qh Q 1) = _ at h; rw [h]
      have := hKQ.1.ne'; field_simp)
    have hA01 : A 0 + A 1 = (1 - s₂) ^ d :=
      zs (hcQ 0) (sub_pos.mpr hs₂.2) (sub_add_cancel _ _) (by
      have h := (zx (qo Q) (hcQ 0)).symm; change _ = ∑ i, Q 0 i 0 at h
      rw [Fin.sum_univ_three, hr2.1, add_zero, hc0 0 0 hp00 hr0.1, hc0 1 0 hr1.1 hr1.2.1] at h
      dsimp only [a, s₂] at h ⊢; change qk Q 0 * (1 - qh Q 0) = _ at h; rw [h]
      have := hKQ.1.ne'; field_simp)
    have hB2 : B 2 = s₂ ^ d := zs (hcQ 0) hs₂.1 (sub_add_cancel _ _) (by
      have h := (vd (qo Q) (hcQ 0)).symm; change _ = ∑ i, Q 1 i 0 at h
      rw [Fin.sum_univ_three, hr0.1, hr1.2.1, add_zero, zero_add, hc1 2 0 hp20 hr2.1] at h
      dsimp only [b, s₂] at h ⊢; change qk Q 0 * qh Q 0 = _ at h; rw [h]
      have := hKQ.2.1.ne'; field_simp)
    have hB12 : B 1 + B 2 = s₁ ^ d := zs (hcQ 1) hs₁.1 (sub_add_cancel _ _) (by
      have h := (vd (qo Q) (hcQ 1)).symm; change _ = ∑ i, Q 1 i 1 at h
      rw [Fin.sum_univ_three, hr0.2.1, zero_add, hc1 1 1 hr1.2.2.2.1 hr1.2.2.1,
        hc1 2 1 hp21 hr2.2.1] at h
      dsimp only [b, s₁] at h ⊢; change qk Q 1 * qh Q 1 = _ at h; rw [h]
      have := hKQ.2.1.ne'; field_simp)
    have hE0 : E 0 / 2 = qu g d s₁ s₂ t₁ := by
      have hs := hQ.2 0; simp only [Fin.sum_univ_three, Fin.sum_univ_two, hr1.2.2.1, hr2.1,
        hr2.2.1, add_zero] at hs
      rw [hc0 0 0 hp00 hr0.1, hc0 0 1 hp01 hr0.2.1, hc0 1 0 hr1.1 hr1.2.1] at hs
      have : E 0 / 2 = A 0 * (a 0 + a 1) + (A 0 + A 1 - A 0) * a 0 :=
        by field_simp at hs ⊢; linarith
      rw [this, show A 1 = A 0 + A 1 - A 0 by ring, hA01, hA0,
        show a 1 = a 0 + a 1 - a 0 by ring, ha_s, ha0]; unfold qu; ring
    have hE1 : E 1 / 2 = qw g d s₁ s₂ t₁ := by
      have hs := hQ.2 1; simp only [Fin.sum_univ_three, Fin.sum_univ_two, hr0.1, hr0.2.1, hr1.2.1,
        zero_add, add_zero] at hs
      rw [hc1 1 1 hr1.2.2.2.1 hr1.2.2.1, hc1 2 0 hp20 hr2.1, hc1 2 1 hp21 hr2.2.1] at hs
      have : E 1 / 2 = B 2 * (b 0 + b 1) + (B 1 + B 2 - B 2) * b 1 :=
        by field_simp at hs ⊢; linarith
      rw [this, show B 1 = B 1 + B 2 - B 2 by ring, hB12, hB2,
        show b 0 = b 0 + b 1 - b 1 by ring, hb_s, hb1]; unfold qw; ring
    have hstat : vc g d s₁ s₂ t₁ := ⟨hs₂.1, hs21, hs₁.2, ht₁,
       by have h := vw hs₁ (hcQ 1)
            (sub_pos.mpr (rpow_lt_one (sub_pos.mpr ht₁.2).le (by linarith) hg.1))
            (rpow_pos_of_pos ht₁.1 g) hKQ.1 hKQ.2.1 hE0 hE1
            (show a 1 = 1 - (1 - t₁) ^ g by linarith) hb1
          unfold vr
          rwa [zj ⟨sub_pos.mpr ht₁.2, by linarith⟩, show 1 - (1 - t₁) = t₁ by ring],
       by have h := vw hs₂ (hcQ 0) (rpow_pos_of_pos (sub_pos.mpr ht₁.2) g)
            (sub_pos.mpr (rpow_lt_one ht₁.1.le ht₁.2 hg.1)) hKQ.1 hKQ.2.1 hE0 hE1 ha0
            (show b 0 = 1 - t₁ ^ g by linarith)
          unfold zz
          rwa [zj ⟨sub_pos.mpr ht₁.2, by linarith⟩, show 1 - (1 - t₁) = t₁ by ring],
       by have h := vw ht₁ (hrQ 1)
            (sub_pos.mpr (rpow_lt_rpow (sub_pos.mpr hs₁.2).le (by linarith) hd.1))
            (sub_pos.mpr (rpow_lt_rpow hs₂.1.le hs21 hd.1)) hKQ.1 hKQ.2.1 hE0 hE1
            (show A 1 = (1 - s₂) ^ d - (1 - s₁) ^ d by linarith)
            (show B 1 = s₁ ^ d - s₂ ^ d by linarith)
          unfold xm
          rwa [zj ⟨sub_pos.mpr hs₁.2, by linarith [hs₁.1]⟩,
            zj ⟨sub_pos.mpr hs₂.2, by linarith [hs₂.1]⟩,
            show 1 - (1 - s₁) = s₁ by ring, show 1 - (1 - s₂) = s₂ by ring]⟩
    have hprod : E 0 * E 1 / 4 = qr g d s₁ s₂ t₁ := by unfold qr; rw [← hE1, ← hE0]; ring
    linarith [zgk hg hd hstat hx hy]

private lemma zbk {g d x y : ℝ} {Q : Fin 2 → Fin 3 → Fin 3 → ℝ} {E : Fin 2 → ℝ}
    (hg : g ∈ Ioo 0 1) (hd : d ∈ Ioo 0 1) (hx : x ∈ Icc 0 1) (hy : y ∈ Icc 0 1)
    (hQ : qn Q) (hrQ : ∀ i, 0 < qg Q i) (hcQ : ∀ j, 0 < qk Q j)
    (smR : StrictMono (qe Q)) (smC : StrictMono (qh Q))
    (hcpos : ∀ i j, 0 < qb Q i j)
    (z00 : Q 1 0 0 = 0) (z01 : Q 1 0 1 = 0) (z02 : Q 1 0 2 = 0)
    (z10 : Q 1 1 0 = 0) (z11 : Q 1 1 1 = 0) (z12 : Q 0 1 2 = 0)
    (z20 : Q 1 2 0 = 0) (z21 : Q 0 2 1 = 0) (z22 : Q 0 2 2 = 0)
    (hKQ : zp Q (1 - g) (1 - d) E) (hpotQ : E 0 * E 1 / 4 ≤ qz g d x y) : False := by
  have hp0 : ∀ i j, Q 1 i j = 0 → 0 < Q 0 i j := fun i j hz => by
    have := hcpos i j; unfold qb at this; linarith
  have hp1 : ∀ i j, Q 0 i j = 0 → 0 < Q 1 i j := fun i j hz => by
    have := hcpos i j; unfold qb at this; linarith
  have hrp0 : qe Q 0 = 0 := by unfold qe qa; simp [Fin.sum_univ_three, z00, z01,
    z02]
  have hcp0 : qh Q 0 = 0 := by unfold qh qf; simp [Fin.sum_univ_three, z00, z10,
    z20]
  have hrp1 : qe Q 1 ∈ Ioo 0 1 :=
    ⟨div_pos (by unfold qa; simp [Fin.sum_univ_three, z10, z11, hp1 1 2 z12]) (hrQ 1),
     (div_lt_one (hrQ 1)).mpr (by
       rw [zl]; unfold qa; simp only [Fin.sum_univ_three]
       linarith [hp0 1 0 z10, hp0 1 1 z11])⟩
  have hrp2 : qe Q 2 ∈ Ioo 0 1 :=
    ⟨div_pos (by
        unfold qa; rw [Fin.sum_univ_three]; linarith [hp1 2 1 z21, hp1 2 2 z22]) (hrQ 2),
     (div_lt_one (hrQ 2)).mpr (by
        rw [zl]; unfold qa; simp only [Fin.sum_univ_three]
        linarith [hp0 2 0 z20])⟩
  have hcp1 : qh Q 1 ∈ Ioo 0 1 :=
    ⟨div_pos (by unfold qf; simp [Fin.sum_univ_three, z01, z11, hp1 2 1 z21]) (hcQ 1),
     (div_lt_one (hcQ 1)).mpr (by
        rw [zn]; unfold qf; simp only [Fin.sum_univ_three]
        linarith [hp0 0 1 z01, hp0 1 1 z11])⟩
  have hcp2 : qh Q 2 ∈ Ioo 0 1 :=
    ⟨div_pos (by
        unfold qf; rw [Fin.sum_univ_three]; linarith [hp1 1 2 z12, hp1 2 2 z22]) (hcQ 2),
     (div_lt_one (hcQ 2)).mpr (by
       rw [zn]; unfold qf; simp only [Fin.sum_univ_three]; linarith [hp0 0 2 z02])⟩
  let s₁ := 1 - qh Q 1; let s₂ := 1 - qh Q 2
  let t₁ := 1 - qe Q 1; let t₂ := 1 - qe Q 2; have hs₂ : 0 < s₂ := sub_pos.mpr hcp2.2
  have hs21 : s₂ < s₁ := sub_lt_sub_left (smC (by omega : (1 : Fin 3) < 2)) 1
  have hs₁ : s₁ < 1 := sub_lt_self 1 hcp1.1; have ht₂ : 0 < t₂ := sub_pos.mpr hrp2.2
  have ht21 : t₂ < t₁ := sub_lt_sub_left (smR (by omega : (1 : Fin 3) < 2)) 1
  have ht₁ : t₁ < 1 := sub_lt_self 1 hrp1.1
  let a : Fin 3 → ℝ := fun j => E 0 * qk Q j * (1 - qh Q j) ^ (1 - d)
  let b : Fin 3 → ℝ := fun j => E 1 * qk Q j * qh Q j ^ (1 - d)
  let A : Fin 3 → ℝ := fun i => E 0 * qg Q i * (1 - qe Q i) ^ (1 - g)
  let B : Fin 3 → ℝ := fun i => E 1 * qg Q i * qe Q i ^ (1 - g)
  have hE0ne := ne_of_gt hKQ.1; have hE1ne := ne_of_gt hKQ.2.1
  have hc0 : ∀ i j, Q 1 i j = 0 → Q 0 i j = (E 0)⁻¹ * (A i * a j) := fun i j hz => by
    have hk := (eq_div_iff (ne_of_gt (mul_pos (hrQ i) (hcQ j)))).mp ((hKQ.2.2.1 i j).2 (hp0 i j hz))
    unfold qb at hk; rw [hz, add_zero] at hk; dsimp only [A, a]; field_simp; linarith
  have hc1 : ∀ i j, Q 0 i j = 0 → Q 1 i j = (E 1)⁻¹ * (B i * b j) := fun i j hz => by
    have hk := (eq_div_iff (ne_of_gt (mul_pos (hrQ i) (hcQ j)))).mp ((hKQ.2.2.2 i j).2 (hp1 i j hz))
    unfold qb at hk; rw [hz, zero_add] at hk; dsimp only [B, b]; field_simp; linarith
  have ha_s : a 0 + a 1 + a 2 = 1 := mul_left_cancel₀ (ne_of_gt (hrQ 0)) (by
    have h := (zx Q (hrQ 0)).symm; rw [hrp0, sub_zero, mul_one] at h; unfold qa at h
    rw [Fin.sum_univ_three, hc0 0 0 z00, hc0 0 1 z01, hc0 0 2 z02] at h
    dsimp only [A] at h; rw [hrp0, sub_zero, one_rpow, mul_one] at h; field_simp at h; linarith)
  have ha01 : a 0 + a 1 = t₁ ^ g := zs (hrQ 1) (lt_trans ht₂ ht21) (sub_add_cancel 1 g) (by
    have h := (zx Q (hrQ 1)).symm; unfold qa at h
    rw [Fin.sum_univ_three, z12, add_zero, hc0 1 0 z10, hc0 1 1 z11] at h
    dsimp only [A, t₁] at h ⊢; field_simp at h; ring_nf at h ⊢; exact h)
  have ha0 : a 0 = t₂ ^ g := zs (hrQ 2) ht₂ (sub_add_cancel 1 g) (by
    have h := (zx Q (hrQ 2)).symm; unfold qa at h
    rw [Fin.sum_univ_three, z21, z22, add_zero, add_zero, hc0 2 0 z20] at h
    dsimp only [A, t₂] at h ⊢; field_simp at h; ring_nf at h ⊢; exact h)
  have hb2 : b 2 = (1 - t₁) ^ g := zs (hrQ 1) (sub_pos.mpr ht₁) (sub_add_cancel 1 g) (by
    have h := (vd Q (hrQ 1)).symm; unfold qa at h
    rw [Fin.sum_univ_three, z10, z11, add_zero, zero_add, hc1 1 2 z12] at h
    dsimp only [B, t₁] at h ⊢; rw [sub_sub_cancel]; field_simp at h; exact h)
  have hb12 : b 1 + b 2 = (1 - t₂) ^ g := zs (hrQ 2) (by linarith) (sub_add_cancel 1 g) (by
    have h := (vd Q (hrQ 2)).symm; unfold qa at h
    rw [Fin.sum_univ_three, z20, zero_add, hc1 2 1 z21, hc1 2 2 z22, ← mul_add, ← mul_add] at h
    dsimp only [B, t₂] at h ⊢; rw [sub_sub_cancel]; field_simp at h; exact h)
  have hA_s : A 0 + A 1 + A 2 = 1 := mul_left_cancel₀ (ne_of_gt (hcQ 0)) (by
    have h := (zx (qo Q) (hcQ 0)).symm
    change qk Q 0 * (1 - qh Q 0) = ∑ i, Q 0 i 0 at h
    rw [hcp0, sub_zero, mul_one, Fin.sum_univ_three, hc0 0 0 z00, hc0 1 0 z10, hc0 2 0 z20] at h
    dsimp only [a] at h; rw [hcp0, sub_zero, one_rpow, mul_one] at h; field_simp at h; linarith)
  have hA01 : A 0 + A 1 = s₁ ^ d := zs (hcQ 1) (lt_trans hs₂ hs21) (sub_add_cancel 1 d) (by
    have h := (zx (qo Q) (hcQ 1)).symm; change _ = ∑ i, Q 0 i 1 at h
    rw [Fin.sum_univ_three, z21, add_zero, hc0 0 1 z01, hc0 1 1 z11] at h
    dsimp only [a, s₁] at h ⊢; field_simp at h; ring_nf at h ⊢; exact h)
  have hA0 : A 0 = s₂ ^ d := zs (hcQ 2) hs₂ (sub_add_cancel 1 d) (by
    have h := (zx (qo Q) (hcQ 2)).symm; change _ = ∑ i, Q 0 i 2 at h
    rw [Fin.sum_univ_three, z12, z22, add_zero, add_zero, hc0 0 2 z02] at h
    dsimp only [a, s₂] at h ⊢; field_simp at h; ring_nf at h ⊢; exact h)
  have hB2 : B 2 = (1 - s₁) ^ d := zs (hcQ 1) (sub_pos.mpr hs₁) (sub_add_cancel 1 d) (by
    have h := (vd (qo Q) (hcQ 1)).symm; change _ = ∑ i, Q 1 i 1 at h
    rw [Fin.sum_univ_three, z01, z11, add_zero, zero_add, hc1 2 1 z21] at h
    dsimp only [b, s₁] at h ⊢; rw [sub_sub_cancel]; field_simp at h; ring_nf at h ⊢; exact h)
  have hB12 : B 1 + B 2 = (1 - s₂) ^ d := zs (hcQ 2) (by linarith) (sub_add_cancel 1 d) (by
    have h := (vd (qo Q) (hcQ 2)).symm; change _ = ∑ i, Q 1 i 2 at h
    rw [Fin.sum_univ_three, z02, zero_add, hc1 1 2 z12, hc1 2 2 z22] at h
    dsimp only [b, s₂] at h ⊢; rw [sub_sub_cancel]; field_simp at h; ring_nf at h ⊢; exact h)
  have hE0 : E 0 / 2 = ze g d s₁ s₂ t₁ t₂ := by
    have hs := hQ.2 0; simp only [Fin.sum_univ_three, z12, z21, z22, add_zero] at hs
    rw [hc0 0 0 z00, hc0 0 1 z01, hc0 0 2 z02, hc0 1 0 z10, hc0 1 1 z11, hc0 2 0 z20] at hs
    have : E 0 / 2 = A 0 * (a 0 + a 1 + a 2) + (A 0 + A 1 - A 0) * (a 0 + a 1) +
      (A 0 + A 1 + A 2 - (A 0 + A 1)) * a 0 := by field_simp at hs ⊢; linarith
    rw [this, hA_s, hA01, hA0, ha_s, ha01, ha0]; unfold ze; ring
  have hE1 : E 1 / 2 = zf g d s₁ s₂ t₁ t₂ := by
    have hs := hQ.2 1
    simp only [Fin.sum_univ_three, z00, z01, z02, z10, z11, z20, add_zero, zero_add] at hs
    rw [hc1 1 2 z12, hc1 2 1 z21, hc1 2 2 z22] at hs
    have : E 1 / 2 = B 2 * (b 1 + b 2) + (B 1 + B 2 - B 2) * b 2 := by field_simp at hs ⊢; linarith
    rw [this, hB12, hB2, hb12, hb2]; unfold zf; ring
  have hstat : ki g d s₁ s₂ t₁ t₂ := ⟨hs₂, hs21, hs₁, ht₂, ht21, ht₁,
     by have h := vw (p := s₁) ⟨lt_trans hs₂ hs21, hs₁⟩ (hcQ 1)
          (sub_pos.mpr (rpow_lt_rpow (sub_pos.mpr ht₁).le (sub_lt_sub_left ht21 1) hg.1))
          (sub_pos.mpr (rpow_lt_rpow ht₂.le ht21 hg.1)) hKQ.2.1 hKQ.1 hE1 hE0
          (by dsimp only [b, s₁] at *; rw [sub_sub_cancel]; linarith)
          (by dsimp only [a, s₁] at *; linarith)
        unfold xm; rw [zj ⟨by linarith, by linarith⟩, zj ⟨by linarith, by linarith⟩,
          sub_sub_cancel, sub_sub_cancel]
        simp only [s₁, s₂, t₁, t₂, sub_sub_cancel] at h ⊢; exact h,
     by have h := vw (p := s₂) ⟨hs₂, lt_trans hs21 hs₁⟩ (hcQ 2)
          (rpow_pos_of_pos (sub_pos.mpr ht₁) g)
          (sub_pos.mpr (rpow_lt_one (lt_trans ht₂ ht21).le ht₁ hg.1)) hKQ.2.1 hKQ.1 hE1 hE0
          (by dsimp only [b, s₂] at *; rw [sub_sub_cancel]; exact hb2)
          (by dsimp only [a, s₂] at *; linarith)
        unfold zz; rw [zj ⟨by linarith, by linarith⟩, sub_sub_cancel]
        simp only [s₁, s₂, t₁, t₂, sub_sub_cancel] at h ⊢; exact h,
     by have h := vw (p := t₁) ⟨lt_trans ht₂ ht21, ht₁⟩ (hrQ 1)
          (sub_pos.mpr (rpow_lt_rpow (sub_pos.mpr hs₁).le (sub_lt_sub_left hs21 1) hd.1))
          (sub_pos.mpr (rpow_lt_rpow hs₂.le hs21 hd.1)) hKQ.2.1 hKQ.1 hE1 hE0
          (by dsimp only [B, t₁] at *; rw [sub_sub_cancel]; linarith)
          (by dsimp only [A, t₁] at *; linarith)
        unfold xm; rw [zj ⟨by linarith, by linarith⟩, zj ⟨by linarith, by linarith⟩,
          sub_sub_cancel, sub_sub_cancel]
        simp only [s₁, s₂, t₁, t₂, sub_sub_cancel] at h ⊢; exact h,
     by have h := vw (p := t₂) ⟨ht₂, lt_trans ht21 ht₁⟩ (hrQ 2)
          (rpow_pos_of_pos (sub_pos.mpr hs₁) d)
          (sub_pos.mpr (rpow_lt_one (lt_trans hs₂ hs21).le hs₁ hd.1)) hKQ.2.1 hKQ.1 hE1 hE0
          (by dsimp only [B, t₂] at *; rw [sub_sub_cancel]; exact hB2)
          (by dsimp only [A, t₂] at *; linarith)
        unfold zz; rw [zj ⟨by linarith, by linarith⟩, sub_sub_cancel]
        simp only [s₁, s₂, t₁, t₂, sub_sub_cancel] at h ⊢; exact h⟩
  have hprod : E 0 * E 1 / 4 = zh g d s₁ s₂ t₁ t₂ := by unfold zh; rw [← hE0, ← hE1]; ring
  linarith [zgj hg hd hstat hx hy]

private lemma zfg {g d x y : ℝ} {P : Fin 2 → Fin 3 → Fin 3 → ℝ} {D : Fin 2 → ℝ}
    (hg : g ∈ Ioo 0 1) (hd : d ∈ Ioo 0 1) (hx : x ∈ Icc 0 1) (hy : y ∈ Icc 0 1)
    (hP : qn P) (hr : ∀ i, 0 < qg P i) (hc : ∀ j, 0 < qk P j)
    (smR : StrictMono (qe P)) (smC : StrictMono (qh P))
    (hcpos : ∀ i j, 0 < qb P i j)
    (hpure : ∀ i j, (0 < P 0 i j ∧ P 1 i j = 0) ∨ (P 0 i j = 0 ∧ 0 < P 1 i j))
    (hprop : ∀ i i' j j', i ≤ i' → j ≤ j' → (i ≠ i' ∨ j ≠ j') → 0 < P 1 i j → P 0 i' j' = 0)
    (hK : zp P (1 - g) (1 - d) D) (hpot : D 0 * D 1 / 4 ≤ qz g d x y) : False := by
  let rcnt (i : Fin 3) : ℕ := (Finset.univ.filter fun j : Fin 3 => 0 < P 1 i j).card
  have hpat : ∀ i : Fin 3, (rcnt i = 0 ∧ P 1 i 0 = 0 ∧ P 1 i 1 = 0 ∧ P 1 i 2 = 0) ∨
      (rcnt i = 1 ∧ P 1 i 0 = 0 ∧ P 1 i 1 = 0 ∧ P 0 i 2 = 0) ∨
      (rcnt i = 2 ∧ P 1 i 0 = 0 ∧ P 0 i 1 = 0 ∧ P 0 i 2 = 0) ∨
      (rcnt i = 3 ∧ P 0 i 0 = 0 ∧ P 0 i 1 = 0 ∧ P 0 i 2 = 0) := fun i => by
    rcases hpure i 0 with ⟨_, z0⟩ | ⟨z0, p0⟩
    · rcases hpure i 1 with ⟨_, z1⟩ | ⟨z1, p1⟩
      · rcases hpure i 2 with ⟨_, z2⟩ | ⟨z2, p2⟩
        · exact Or.inl ⟨card_eq_zero.mpr (filter_eq_empty_iff.mpr fun j _ => by
            fin_cases j <;> simp [z0, z1, z2]), z0, z1, z2⟩
        · refine Or.inr (Or.inl ⟨?_, z0, z1, z2⟩); dsimp only [rcnt]
          rw [show (Finset.univ.filter fun j : Fin 3 => 0 < P 1 i j) = {2} by
            ext j; fin_cases j <;> simp [z0, z1, p2]]; rfl
      · have z2 := hprop i i 1 2 le_rfl (by omega) (Or.inr (by omega)) p1
        have p2 : 0 < P 1 i 2 := by have := hcpos i 2; unfold qb at this; linarith
        refine Or.inr (Or.inr (Or.inl ⟨?_, z0, z1, z2⟩)); dsimp only [rcnt]
        rw [show (Finset.univ.filter fun j : Fin 3 => 0 < P 1 i j) = {1, 2} by
          ext j; fin_cases j <;> simp [z0, p1, p2]]; rfl
    · have z1 := hprop i i 0 1 le_rfl (by omega) (Or.inr (by omega)) p0
      have z2 := hprop i i 0 2 le_rfl (by omega) (Or.inr (by omega)) p0
      have p1 : 0 < P 1 i 1 := by have := hcpos i 1; unfold qb at this; linarith
      have p2 : 0 < P 1 i 2 := by have := hcpos i 2; unfold qb at this; linarith
      refine Or.inr (Or.inr (Or.inr ⟨?_, z0, z1, z2⟩)); dsimp only [rcnt]
      rw [show (Finset.univ.filter fun j : Fin 3 => 0 < P 1 i j) = Finset.univ by
        ext j; fin_cases j <;> simp [p0, p1, p2]]; rfl
  have hmono : ∀ i₁ i₂ : Fin 3, i₁ < i₂ → rcnt i₁ < rcnt i₂ := fun i₁ i₂ hlt => by
    have hsub : (Finset.univ.filter fun j => 0 < P 1 i₁ j) ⊆
        Finset.univ.filter fun j => 0 < P 1 i₂ j := fun j hj => by
      have z := hprop i₁ i₂ j j hlt.le le_rfl (Or.inl (ne_of_lt hlt)) (mem_filter.mp hj).2
      have := hcpos i₂ j; unfold qb at this
      exact mem_filter.mpr ⟨Finset.mem_univ j, by linarith⟩
    refine lt_of_le_of_ne (card_le_card hsub) fun heq =>
      zen hP hr hc smR hcpos hpure hg.1 hK hlt fun j => ?_
    have hm := Finset.ext_iff.mp (eq_of_subset_of_card_le hsub heq.ge) j
    simp only [mem_filter, Finset.mem_univ, true_and] at hm
    exact ⟨fun z => le_antisymm (le_of_not_gt fun p => by linarith [hm.mpr p]) (hP.1 1 i₂ j),
      fun z => le_antisymm (le_of_not_gt fun p => by linarith [hm.mp p]) (hP.1 1 i₁ j)⟩
  have hcol_neq : ∀ j₁ j₂ : Fin 3, j₁ < j₂ → (∀ i, P 1 i j₁ = 0 ↔ P 1 i j₂ = 0) → False :=
    fun j₁ j₂ hlt hset => zen (zv hP) hc hr smC
      (fun j i => hcpos i j) (fun j i => hpure i j) hd.1 (wh hK) hlt hset
  have c01 := hmono 0 1 (by omega); have c12 := hmono 1 2 (by omega)
  have c23 : rcnt 2 ≤ 3 := card_le_univ _
  have hnz : ∀ i j, P 0 i j = 0 → P 1 i j ≠ 0 := fun i j z =>
    ne_of_gt (by have := hcpos i j; unfold qb at this; linarith)
  rcases hpat 0 with ⟨e0, a0, b0, c0⟩ | ⟨e0, a0, b0, c0⟩ | ⟨e0, _⟩ | ⟨e0, _⟩
  · rcases hpat 1 with ⟨e1, _⟩ | ⟨e1, a1, b1, c1⟩ | ⟨e1, _, b1, c1⟩ | ⟨e1, _⟩
    · omega
    · rcases hpat 2 with ⟨e2, _⟩ | ⟨e2, _⟩ | ⟨_, a2, b2, c2⟩ | ⟨_, a2, b2, _⟩
      · omega
      · omega
      · exact zbk hg hd hx hy hP hr hc smR smC hcpos a0 b0 c0 a1 b1 c1 a2 b2 c2 hK hpot
      · exact hcol_neq 0 1 (by omega) fun i => by
          fin_cases i <;> simp [a0, b0, a1, b1, hnz 2 0 a2, hnz 2 1 b2]
    · rcases hpat 2 with ⟨e2, _⟩ | ⟨e2, _⟩ | ⟨e2, _⟩ | ⟨_, _, b2, c2⟩
      · omega
      · omega
      · omega
      · exact hcol_neq 1 2 (by omega) fun i => by
          fin_cases i <;> simp [b0, c0, hnz 1 1 b1, hnz 1 2 c1, hnz 2 1 b2, hnz 2 2 c2]
    · omega
  · rcases hpat 1 with ⟨e1, _⟩ | ⟨e1, _⟩ | ⟨_, a1, b1, c1⟩ | ⟨e1, _⟩
    · omega
    · omega
    · rcases hpat 2 with ⟨e2, _⟩ | ⟨e2, _⟩ | ⟨e2, _⟩ | ⟨_, a2, b2, c2⟩
      · omega
      · omega
      · omega
      · rcases jb hP hr hc smR smC hK with ⟨hQ, hrQ, hcQ, smRQ, smCQ, hKQ⟩
        exact zbk hg hd hx hy hQ hrQ hcQ smRQ smCQ
          (fun i j => by
            simpa only [qb, zg, zq, Fin.revPerm_apply,
              show (1 : Fin 2) - 0 = 1 from rfl, show (1 : Fin 2) - 1 = 0 from rfl, add_comm]
              using hcpos i.rev j.rev)
          c2 b2 a2 c1 b1 a1 c0 b0 a0 hKQ
          (by simpa only [show (1 : Fin 2) - 0 = 1 from rfl,
            show (1 : Fin 2) - 1 = 0 from rfl, mul_comm (D 1)] using hpot)
    · omega
  · omega
  · omega

private lemma zgw {P : Fin 2 → Fin 2 → Fin 2 → ℝ} (hP : qn P)
    (hr : ∀ i, 0 < qg P i) (hc : ∀ j, 0 < qk P j)
    (hx : qc P ∈ Ioo 0 (log 2)) (hy : qd P ∈ Ioo 0 (log 2))
    (hpure : ∀ i j, (0 < P 0 i j ∧ P 1 i j = 0) ∨ (P 0 i j = 0 ∧ 0 < P 1 i j))
    (hprop : ∀ i i' j j', i ≤ i' → j ≤ j' → (i ≠ i' ∨ j ≠ j') → 0 < P 1 i j → P 0 i' j' = 0) :
    (∀ a i j, P a i j = vg (halfCoordInv (qd P)) (halfCoordInv (qc P)) a i j) ∨
    (∀ a i j, P a i j =
      vt (halfCoordInv (qd P)) (halfCoordInv (qc P)) a i j) := by
  have h00_01 : ∀ {Q : Fin 2 → Fin 2 → Fin 2 → ℝ}, qn Q → (∀ i, 0 < qg Q i) →
      (∀ j, 0 < qk Q j) → Q 1 0 0 = 0 → Q 1 0 1 = 0 → Q 1 1 0 = 0 → Q 0 1 1 = 0 →
      ∀ a i j, Q a i j = vg (halfCoordInv (qd Q)) (halfCoordInv (qc Q)) a i j := by
    intro Q hQ hrQ hcQ z00 z01 z10 z11
    have q11 : Q 1 1 1 = 1 / 2 := by
      have := hQ.2 1; simpa only [Fin.sum_univ_two, z00, z01, z10, add_zero, zero_add] using this
    have hinv : ∀ {R : Fin 2 → Fin 2 → Fin 2 → ℝ}, qn R → 0 < qg R 0 →
        R 1 0 0 = 0 → R 1 0 1 = 0 → R 1 1 0 = 0 → R 0 1 1 = 0 → R 1 1 1 = 1 / 2 →
        qg R 1 = halfCoordInv (qc R) ∧ R 0 1 0 = qg R 1 - 1 / 2 := by
      intro R hR hr0 a0 b0 c0 d0 e1
      have heq : qg R 1 = R 0 1 0 + 1 / 2 := by
        unfold qg qb; simp [Fin.sum_univ_two, c0, d0, e1]
      have hmem : qg R 1 ∈ Icc (1 / 2) 1 := ⟨by linarith [hR.1 0 1 0],
        by have := vb hR; rw [Fin.sum_univ_two] at this; linarith⟩
      have hHc : qc R = halfCoordMap (qg R 1) := by
        unfold qc halfCoordMap qa
        simp only [Fin.sum_univ_two, a0, b0, c0, d0, e1, add_zero, zero_add, qt]
        have e0 : qg R 0 = R 0 0 0 + R 0 0 1 := by unfold qg qb; simp [Fin.sum_univ_two,
          a0, b0]
        have e2 : R 0 1 0 = qg R 1 - 1 / 2 := by linarith
        rw [e0, e2]; ring
      exact ⟨by rw [hHc, xb hmem], by linarith⟩
    rcases hinv hQ (hrQ 0) z00 z01 z10 z11 q11 with ⟨hb, eq10⟩
    rcases hinv (zv hQ) (hcQ 0) z00 z10 z01 z11 q11 with ⟨ha, eq01⟩
    change qk Q 1 = halfCoordInv (qd Q) at ha; change Q 0 0 1 = qk Q 1 - 1 / 2 at eq01
    have q00 : Q 0 0 0 = 3 / 2 - qk Q 1 - qg Q 1 := by
      have := hQ.2 0; simp only [Fin.sum_univ_two, z11, add_zero] at this; linarith
    intro a i j; rw [← ha, ← hb]
    fin_cases a <;> fin_cases i <;> fin_cases j <;>
      simp [vg, halfFourAtomPMF, z00, z01, z10, z11, q11, q00] <;> linarith
  rcases hpure 0 0 with ⟨_, z00⟩ | ⟨z00, p00⟩
  · rcases hpure 0 1 with ⟨_, z01⟩ | ⟨z01, p01⟩
    · rcases hpure 1 0 with ⟨_, z10⟩ | ⟨z10, p10⟩
      · rcases hpure 1 1 with ⟨_, z11⟩ | ⟨z11, _⟩
        · exfalso; have := hP.2 1; simp [Fin.sum_univ_two, z00, z01, z10, z11] at this
        · exact Or.inl (h00_01 hP hr hc z00 z01 z10 z11)
      · have z11 := hprop 1 1 0 1 le_rfl (by omega) (Or.inr Fin.zero_ne_one) p10
        have : qc P = 0 := by
          unfold qc qa qg qb; simp [Fin.sum_univ_two, z00, z01, z10, z11, qt]
        linarith [hx.1]
    · have z11 := hprop 0 1 1 1 (by omega) le_rfl (Or.inl Fin.zero_ne_one) p01
      rcases hpure 1 0 with ⟨_, z10⟩ | ⟨z10, _⟩
      · have : qd P = 0 := by
          unfold qd qf qk qb; simp [Fin.sum_univ_two, z00, z01, z10, z11, qt]
        linarith [hy.1]
      · refine Or.inr fun a i j => ?_
        let sw : Fin 2 ≃ Fin 2 := Equiv.swap 0 1; let Q := zg sw sw (zq P)
        have hHcQ : qc Q = qc P := (kn sw sw (zq P)).1.trans (zbh P).1
        have hHdQ : qd Q = qd P :=
          (kn sw sw (zq P)).2.1.trans (zbh P).2.1
        have hrQ : ∀ k, 0 < qg Q k := fun k => lt_of_lt_of_eq (hr (sw k))
          ((sum_congr rfl fun _ _ => add_comm _ _).trans
            (Fintype.sum_equiv sw _ _ fun _ => rfl).symm)
        have hcQ : ∀ k, 0 < qk Q k := fun k => lt_of_lt_of_eq (hc (sw k))
          ((sum_congr rfl fun _ _ => add_comm _ _).trans
            (Fintype.sum_equiv sw _ _ fun _ => rfl).symm)
        have hQeq := h00_01 (kr sw sw (zep hP)) hrQ hcQ
          z11 z10 z01 z00 (1 - a) (sw i) (sw j)
        rw [hHcQ, hHdQ] at hQeq
        fin_cases a <;> fin_cases i <;> fin_cases j <;>
          simpa [Q, zg, zq, sw, vg, vt,
            zgx] using hQeq
  · exfalso
    have z01 := hprop 0 0 0 1 le_rfl (by omega) (Or.inr Fin.zero_ne_one) p00
    have z10 := hprop 0 1 0 0 (by omega) le_rfl (Or.inl Fin.zero_ne_one) p00
    have z11 := hprop 0 1 0 1 (by omega) (by omega) (Or.inl Fin.zero_ne_one) p00
    have := hP.2 0; simp [Fin.sum_univ_two, z00, z01, z10, z11] at this

private lemma zfp {lam mu : ℝ} {P : Fin 2 → Fin 2 → Fin 2 → ℝ} {D : Fin 2 → ℝ}
    (hlam : lam ∈ Ioo 0 1) (hmu : mu ∈ Ioo 0 1) (hP : qn P)
    (hr : ∀ i, 0 < qg P i) (hc : ∀ j, 0 < qk P j)
    (smR : StrictMono (qe P)) (smC : StrictMono (qh P))
    (hcpos : ∀ i j, 0 < qb P i j)
    (hprop : ∀ i i' j j', i ≤ i' → j ≤ j' → (i ≠ i' ∨ j ≠ j') → 0 < P 1 i j → P 0 i' j' = 0)
    (hK : zp P lam mu D) (im jm : Fin 2) (hmix : 0 < P 0 im jm ∧ 0 < P 1 im jm)
    (hpure : ∀ i j, (i, j) ≠ (im, jm) →
      (0 < P 0 i j ∧ P 1 i j = 0) ∨ (P 0 i j = 0 ∧ 0 < P 1 i j)) : False := by
  have h00_T1 : ∀ {l m : ℝ} {Q : Fin 2 → Fin 2 → Fin 2 → ℝ} {E : Fin 2 → ℝ},
      m ∈ Ioo 0 1 → qn Q → (∀ i, 0 < qg Q i) → (∀ j, 0 < qk Q j) →
      StrictMono (qh Q) → zp Q l m E →
      0 < Q 0 0 0 → Q 1 0 0 = 0 → 0 < Q 0 0 1 → Q 1 0 1 = 0 →
      0 < Q 1 1 0 → Q 0 1 1 = 0 → 0 < Q 1 1 1 → False := by
    intro l m Q E hm hQ hrQ hcQ smCQ hKQ p00 z00 p01 z01 p101 z11 p11
    have k0 : ∀ i j, 0 < Q 0 i j → qb Q i j =
        E 0 * qg Q i * (1 - qe Q i) ^ l * qk Q j * (1 - qh Q j) ^ m :=
      fun i j hp => by
        have := (eq_div_iff (ne_of_gt (mul_pos (hrQ i) (hcQ j)))).mp ((hKQ.2.2.1 i j).2 hp)
        linarith
    have k1 : ∀ i j, 0 < Q 1 i j → qb Q i j =
        E 1 * qg Q i * qe Q i ^ l * qk Q j * qh Q j ^ m :=
      fun i j hp => by
        have := (eq_div_iff (ne_of_gt (mul_pos (hrQ i) (hcQ j)))).mp ((hKQ.2.2.2 i j).2 hp)
        linarith
    let q₀ := qh Q 0; let q₁ := qh Q 1
    have hq₁ : q₁ ∈ Ioo 0 1 :=
      ⟨div_pos (by unfold qf; simp [Fin.sum_univ_two, z01, p11]) (hcQ 1),
       (div_lt_one (hcQ 1)).mpr (by
         rw [zn]; unfold qf; simp only [Fin.sum_univ_two]; linarith)⟩
    have hrp0 : qe Q 0 = 0 := by unfold qe qa; simp [Fin.sum_univ_two, z00, z01]
    have eA : E 0 * qg Q 0 = (1 - q₁) ^ (1 - m) :=
      zs (hcQ 1) (sub_pos.mpr hq₁.2) (add_sub_cancel m 1) (by
        have h := k0 0 1 p01; have hw := zx (qo Q) (hcQ 1)
        change ∑ i : Fin 2, Q 0 i 1 = qk Q 1 * (1 - q₁) at hw; rw [Fin.sum_univ_two] at hw
        unfold qb at h; rw [z01, add_zero, hrp0, sub_zero, one_rpow, mul_one] at h
        rw [z11, add_zero] at hw; rw [← hw, h]; ring)
    have eB : E 1 * qg Q 1 * qe Q 1 ^ l = q₁ ^ (1 - m) :=
      zs (hcQ 1) hq₁.1 (add_sub_cancel m 1) (by
        have h := k1 1 1 p11; have hw := vd (qo Q) (hcQ 1)
        change ∑ i : Fin 2, Q 1 i 1 = qk Q 1 * q₁ at hw; rw [Fin.sum_univ_two] at hw
        unfold qb at h; rw [z11, zero_add] at h; rw [z01, zero_add] at hw; rw [← hw, h]; ring)
    have h1 : q₀ ^ (1 - (1 - m)) * q₁ ^ (1 - m) +
        (1 - q₀) ^ (1 - (1 - m)) * (1 - q₁) ^ (1 - m) = 1 := by
      simp only [sub_sub_cancel]; refine mul_left_cancel₀ (ne_of_gt (hcQ 0)) ?_
      have hc0 : qk Q 0 = qb Q 0 0 + qb Q 1 0 := Fin.sum_univ_two _
      rw [k0 0 0 p00, k1 1 0 p101, hrp0, sub_zero, one_rpow, mul_one] at hc0
      have hlin : E 0 * qg Q 0 * qk Q 0 * (1 - q₀) ^ m +
          E 1 * qg Q 1 * qe Q 1 ^ l * qk Q 0 * q₀ ^ m =
          qk Q 0 * (q₀ ^ m * (E 1 * qg Q 1 * qe Q 1 ^ l) +
            (1 - q₀) ^ m * (E 0 * qg Q 0)) := by ring
      rw [hlin, eA, eB] at hc0; linarith
    linarith [zhp (g := 1 - m) ⟨sub_pos.mpr hm.2, sub_lt_self 1 hm.1⟩
      (jj hQ 0) (jj hQ 1) (ne_of_lt (smCQ Fin.zero_lt_one))]
  have h10 : ∀ {l m : ℝ} {Q : Fin 2 → Fin 2 → Fin 2 → ℝ} {E : Fin 2 → ℝ},
      l ∈ Ioo 0 1 → m ∈ Ioo 0 1 → qn Q → (∀ i, 0 < qg Q i) →
      (∀ j, 0 < qk Q j) → StrictMono (qe Q) → StrictMono (qh Q) →
      zp Q l m E → 0 < Q 0 0 0 → Q 1 0 0 = 0 → 0 < Q 0 1 0 → 0 < Q 1 1 0 →
      Q 0 1 1 = 0 → 0 < Q 1 1 1 →
      ((0 < Q 0 0 1 ∧ Q 1 0 1 = 0) ∨ (Q 0 0 1 = 0 ∧ 0 < Q 1 0 1)) → False := by
    intro l m Q E hl hm hQ hrQ hcQ smRQ smCQ hKQ p00 z00 p100 p101 z11 p11 h01
    rcases h01 with ⟨p01, z01⟩ | ⟨z01, p01⟩
    · exact h00_T1 hm hQ hrQ hcQ smCQ hKQ p00 z00 p01 z01 p101 z11 p11
    · rcases jb (zv hQ) hcQ hrQ smCQ smRQ (wh hKQ)
        with ⟨hR, hrR, hcR, _, smCR, hKR⟩
      exact h00_T1 hl hR hrR hcR smCR hKR p11 z11 p01 z01 p100 z00 p00
  have h00_mix : ∀ {l m : ℝ} {Q : Fin 2 → Fin 2 → Fin 2 → ℝ} {E : Fin 2 → ℝ},
      m ∈ Ioo 0 1 → qn Q → (∀ i, 0 < qg Q i) → (∀ j, 0 < qk Q j) →
      StrictMono (qh Q) → zp Q l m E → 0 < Q 1 0 0 →
      Q 0 0 1 = 0 → 0 < Q 1 0 1 → 0 < Q 1 1 0 → Q 0 1 1 = 0 → 0 < Q 1 1 1 → False := by
    intro l m Q E hm hQ hrQ hcQ smCQ hKQ p00 z01 p01 p10 z11 p11
    have k1 : ∀ i j, 0 < Q 1 i j → qb Q i j =
        E 1 * qg Q i * qe Q i ^ l * qk Q j * qh Q j ^ m := fun i j hp => by
      have := (eq_div_iff (ne_of_gt (mul_pos (hrQ i) (hcQ j)))).mp ((hKQ.2.2.2 i j).2 hp); linarith
    have hq1 : qh Q 1 = 1 := (div_eq_one_iff_eq (ne_of_gt (hcQ 1))).mpr (by
      rw [zn]; unfold qf; simp [Fin.sum_univ_two, z01, z11])
    have hB : E 1 * qg Q 0 * qe Q 0 ^ l + E 1 * qg Q 1 * qe Q 1 ^ l = 1 :=
      mul_left_cancel₀ (ne_of_gt (hcQ 1)) (by
        have h : qk Q 1 = qb Q 0 1 + qb Q 1 1 := Fin.sum_univ_two _
        rw [k1 0 1 p01, k1 1 1 p11, hq1, one_rpow] at h; linarith)
    have h1 : qh Q 0 ^ m = 1 := mul_left_cancel₀ (ne_of_gt (hcQ 0)) (by
      have h : qk Q 0 = qb Q 0 0 + qb Q 1 0 := Fin.sum_univ_two _
      have he : qb Q 0 0 + qb Q 1 0 = qk Q 0 * (E 1 * qg Q 0 * qe Q 0 ^ l +
        E 1 * qg Q 1 * qe Q 1 ^ l) * qh Q 0 ^ m := by
        rw [k1 0 0 p00, k1 1 0 p10]; ring
      rw [hB, mul_one] at he; linarith)
    linarith [rpow_lt_one (jj hQ 0).1 (hq1 ▸ smCQ Fin.zero_lt_one) hm.1]
  fin_cases im <;> fin_cases jm
  · have z01 := hprop 0 0 0 1 le_rfl (by omega) (Or.inr Fin.zero_ne_one) hmix.2
    have z10 := hprop 0 1 0 0 (by omega) le_rfl (Or.inl Fin.zero_ne_one) hmix.2
    have z11 := hprop 0 1 0 1 (by omega) (by omega) (Or.inl Fin.zero_ne_one) hmix.2
    exact h00_mix hmu hP hr hc smC hK hmix.2 z01
      (by have := hcpos 0 1; unfold qb at this; linarith)
      (by have := hcpos 1 0; unfold qb at this; linarith) z11
      (by have := hcpos 1 1; unfold qb at this; linarith)
  · dsimp only [Fin.zero_eta, Fin.mk_one, Fin.isValue] at hmix
    have h00 := (hpure 0 0 (by simp)).resolve_right fun h => by
      linarith [hprop 0 0 0 1 le_rfl (by omega) (Or.inr Fin.zero_ne_one) h.2, hmix.1]
    have z11 := hprop 0 1 1 1 (by omega) le_rfl (Or.inl Fin.zero_ne_one) hmix.2
    exact h10 hmu hlam (zv hP) hc hr smC smR (wh hK)
      h00.1 h00.2 hmix.1 hmix.2 z11 (by have := hcpos 1 1; unfold qb qo at *; linarith)
      (hpure 1 0 (by simp))
  · dsimp only [Fin.zero_eta, Fin.mk_one, Fin.isValue] at hmix
    have h00 := (hpure 0 0 (by simp)).resolve_right fun h => by
      linarith [hprop 0 1 0 0 (by omega) le_rfl (Or.inl Fin.zero_ne_one) h.2, hmix.1]
    have z11 := hprop 1 1 0 1 le_rfl (by omega) (Or.inr Fin.zero_ne_one) hmix.2
    exact h10 hlam hmu hP hr hc smR smC hK h00.1 h00.2 hmix.1 hmix.2 z11
      (by have := hcpos 1 1; unfold qb at this; linarith) (hpure 0 1 (by simp))
  · dsimp only [Fin.mk_one, Fin.isValue] at hmix
    have h00 := (hpure 0 0 (by simp)).resolve_right fun h => by
      linarith [hprop 0 1 0 1 (by omega) (by omega) (Or.inl Fin.zero_ne_one) h.2, hmix.1]
    have h01 := (hpure 0 1 (by simp)).resolve_right fun h => by
      linarith [hprop 0 1 1 1 (by omega) le_rfl (Or.inl Fin.zero_ne_one) h.2, hmix.1]
    have h10 := (hpure 1 0 (by simp)).resolve_right fun h => by
      linarith [hprop 1 1 0 1 le_rfl (by omega) (Or.inr Fin.zero_ne_one) h.2, hmix.1]
    rcases jb hP hr hc smR smC hK with ⟨hQ, hrQ, hcQ, _, smCQ, hKQ⟩
    exact h00_mix hmu hQ hrQ hcQ smCQ hKQ hmix.1 h10.2 h10.1 h01.1 h00.2 h00.1

private lemma zfo {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hP : qn P) (hsr : xl P)
    (hx : qc P ∈ Ioo 0 (log 2)) (hy : qd P ∈ Ioo 0 (log 2))
    (hxy : halfCoordInv (qd P) * halfCoordInv (qc P) < 1 / 2)
    (hM2 : 2 ≤ M) (hN2 : 2 ≤ N) (hcell_pos : ∀ i j, 0 < qb P i j) {D : Fin 2 → ℝ}
    (hK : zp P (qy (halfCoordInv (qd P)) (halfCoordInv (qc P)))
      (qv (halfCoordInv (qd P)) (halfCoordInv (qc P))) D)
    (hpot : D 0 * D 1 / 4 ≤ qz (1 - qy (halfCoordInv (qd P)) (halfCoordInv (qc P)))
        (1 - qv (halfCoordInv (qd P)) (halfCoordInv (qc P)))
        ((2 * halfCoordInv (qd P) - 1) / (2 * halfCoordInv (qd P)))
        ((2 * halfCoordInv (qc P) - 1) / (2 * halfCoordInv (qc P))))
    (hMk : M + (Finset.univ.filter fun ij : Fin M × Fin N =>
        0 < P 0 ij.1 ij.2 ∧ 0 < P 1 ij.1 ij.2).card ≤ 3)
    (hNk : N + (Finset.univ.filter fun ij : Fin M × Fin N =>
        0 < P 0 ij.1 ij.2 ∧ 0 < P 1 ij.1 ij.2).card ≤ 3) :
    ∃ (hM : M = 2) (hN : N = 2), (∀ a i j, P a (hM ▸ i) (hN ▸ j) =
          vg (halfCoordInv (qd P)) (halfCoordInv (qc P)) a i j) ∨
      (∀ a i j, P a (hM ▸ i) (hN ▸ j) =
          vt (halfCoordInv (qd P)) (halfCoordInv (qc P)) a i j) := by
  have hα := qx hy; have hβ := qx hx
  have hlam := va hα hβ hxy; have hmu := kt hα hβ hxy
  have hg : 1 - qy (halfCoordInv (qd P)) (halfCoordInv (qc P)) ∈ Ioo 0 1 :=
    ⟨sub_pos.mpr hlam.2, sub_lt_self 1 hlam.1⟩
  have hd : 1 - qv (halfCoordInv (qd P)) (halfCoordInv (qc P)) ∈ Ioo 0 1 :=
    ⟨sub_pos.mpr hmu.2, sub_lt_self 1 hmu.1⟩
  have hxW : (2 * halfCoordInv (qd P) - 1) / (2 * halfCoordInv (qd P)) ∈ Icc 0 1 :=
    ⟨div_nonneg (by linarith [hα.1]) (by linarith [hα.1]),
     (div_le_one (by linarith [hα.1])).mpr (by linarith)⟩
  have hyW : (2 * halfCoordInv (qc P) - 1) / (2 * halfCoordInv (qc P)) ∈ Icc 0 1 :=
    ⟨div_nonneg (by linarith [hβ.1]) (by linarith [hβ.1]),
     (div_le_one (by linarith [hβ.1])).mpr (by linarith)⟩
  rcases zff hP hsr hlam.1 hmu.1 hK with ⟨_, _, hprop⟩
  rcases hsr with ⟨hr, hc, smR, smC⟩
  have hor : ∀ i j, 0 < P 0 i j ∨ 0 < P 1 i j := fun i j => by
    by_cases h : 0 < P 0 i j
    · exact Or.inl h
    · exact Or.inr (by have := hcell_pos i j; unfold qb at this; linarith [hP.1 0 i j])
  let Smix := Finset.univ.filter fun ij : Fin M × Fin N => 0 < P 0 ij.1 ij.2 ∧ 0 < P 1 ij.1 ij.2
  rcases Nat.eq_zero_or_pos Smix.card with hk0 | hkpos
  · have hpure : ∀ i j, (0 < P 0 i j ∧ P 1 i j = 0) ∨ (P 0 i j = 0 ∧ 0 < P 1 i j) := fun i j => by
      have hnm : ¬ (0 < P 0 i j ∧ 0 < P 1 i j) := fun hm =>
        absurd (Finset.card_pos.mpr ⟨(i, j), show (i, j) ∈ Smix from
          mem_filter.mpr ⟨Finset.mem_univ _, hm⟩⟩) (by omega)
      exact (hor i j).imp (fun h0 => ⟨h0, le_antisymm (le_of_not_gt fun h1 => hnm ⟨h0,
        h1⟩) (hP.1 1 i j)⟩)
        (fun h1 => ⟨le_antisymm (le_of_not_gt fun h0 => hnm ⟨h0, h1⟩) (hP.1 0 i j), h1⟩)
    have hK' : zp P (1 - (1 - qy (halfCoordInv (qd P)) (halfCoordInv (qc P))))
        (1 - (1 - qv (halfCoordInv (qd P)) (halfCoordInv (qc P)))) D := by
      simpa only [sub_sub_cancel] using hK
    by_cases hM3 : M = 3
    · subst hM3; by_cases hN3 : N = 3
      · subst hN3; exact (zfg hg hd hxW hyW hP hr hc smR smC hcell_pos hpure hprop hK'
          hpot).elim
      · obtain rfl : N = 2 := by omega
        exact (zec hg hd hxW hyW hP hr hc smR smC hcell_pos hpure hprop hK' hpot).elim
    · obtain rfl : M = 2 := by omega
      by_cases hN3 : N = 3
      · subst hN3
        exact (zec hd hg hyW hxW (zv hP) hc hr smC smR
          (fun j i => hcell_pos i j) (fun j i => hpure i j)
          (fun j j' i i' hj hi hne hp => hprop i i' j j' hi hj hne.symm hp)
          (wh hK') (zfb _ _ _ _ ▸ hpot)).elim
      · obtain rfl : N = 2 := by omega
        exact ⟨rfl, rfl, zgw hP hr hc hx hy hpure hprop⟩
  · obtain rfl : M = 2 := by dsimp [Smix] at *; omega
    obtain rfl : N = 2 := by dsimp [Smix] at *; omega
    obtain ⟨⟨im, jm⟩, hS⟩ := card_eq_one.mp (show Smix.card = 1 by dsimp [Smix] at *; omega)
    have him : (im, jm) ∈ Smix := hS ▸ Finset.mem_singleton_self _
    refine (zfp hlam hmu hP hr hc smR smC hcell_pos hprop hK im jm
      (mem_filter.mp him).2 fun i j hne => ?_).elim
    have hnm : ¬ (0 < P 0 i j ∧ 0 < P 1 i j) := fun hm =>
      hne (Finset.mem_singleton.mp (hS ▸ mem_filter.mpr ⟨Finset.mem_univ _, hm⟩))
    exact (hor i j).imp (fun h0 => ⟨h0, le_antisymm (le_of_not_gt fun h1 => hnm ⟨h0,
      h1⟩) (hP.1 1 i j)⟩)
      (fun h1 => ⟨le_antisymm (le_of_not_gt fun h0 => hnm ⟨h0, h1⟩) (hP.1 0 i j), h1⟩)

private lemma zfn {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hP : qn P) (hsr : xl P)
    (hmin : ∀ Q : Fin 2 → Fin M → Fin N → ℝ, qn Q → qp P ≤ qp Q)
    (hx : qc P ∈ Ioo 0 (log 2)) (hy : qd P ∈ Ioo 0 (log 2))
    (hxy : halfCoordInv (qd P) * halfCoordInv (qc P) < 1 / 2) (hM2 : 2 ≤ M)
    (hru : ∀ i j₁ j₂, zr P i j₁ → zr P i j₂ → j₁ = j₂)
    (h4 : 4 ≤ M + (Finset.univ.filter fun ij : Fin M × Fin N =>
        0 < P 0 ij.1 ij.2 ∧ 0 < P 1 ij.1 ij.2).card) :
    ∃ (m : ℕ) (_ : M = m + 1) (f : Fin M → ℝ) (i₀ : Fin M),
      let Q : Fin 2 → Fin M → Fin N → ℝ := fun a i j => f i * P a i j
      (∀ i, 0 ≤ f i) ∧ f i₀ = 0 ∧ qn Q ∧ qc Q = qc P ∧ qd Q = qd P ∧
      qp Q ≤ qp P ∧ (∀ j, qk Q j = qk P j) ∧ (∀ j, qh Q j = qh P j) := by
  obtain ⟨ξ, hnz, hseg, c₁, haff⟩ := zhh hP hsr hmin hx hy hxy hM2 hru h4
  have hsum : (∑ i, qg P i * ξ i) = 0 := by
    obtain ⟨r, hr, Hr⟩ := Metric.mem_nhds_iff.mp (eventually_all.mpr fun i =>
      ((show Continuous fun t : ℝ => 1 + t * ξ i by fun_prop).continuousAt.eventually
        (Ioi_mem_nhds (show (0 : ℝ) < 1 + 0 * ξ i by simp))).mono fun _ => le_of_lt)
    have hs1 := vb (hseg (r / 2) (Hr (by
      rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos (half_pos hr)]
      exact half_lt_self hr))).1
    have hre : ∀ i, qg (fun a k j => (1 + r / 2 * ξ k) * P a k j) i =
        qg P i + r / 2 * (qg P i * ξ i) := fun _ => by
      unfold qg qb; simp_rw [← mul_add, ← mul_sum]; ring
    simp_rw [hre, sum_add_distrib, ← mul_sum, vb hP] at hs1
    exact (mul_eq_zero.mp (show r / 2 * ∑ i, qg P i * ξ i =
      0 by linarith)).resolve_left (half_pos hr).ne'
  rcases zib hsr.1 hsum hnz with ⟨⟨t₁, ht₁, n₁, i₁, z₁⟩, ⟨t₂, ht₂, n₂, i₂, z₂⟩⟩
  obtain ⟨t, hnn, ⟨i₀, hi₀⟩, hle⟩ :
      ∃ t, (∀ i, 0 ≤ 1 + t * ξ i) ∧ (∃ i₀, 1 + t * ξ i₀ = 0) ∧ c₁ * t ≤ 0 :=
    if hc : c₁ ≤ 0 then ⟨t₁, n₁, ⟨i₁, z₁⟩, mul_nonpos_of_nonpos_of_nonneg hc ht₁.le⟩
    else ⟨t₂, n₂, ⟨i₂, z₂⟩, mul_nonpos_of_nonneg_of_nonpos (not_le.mp hc).le ht₂.le⟩
  rcases hseg t hnn with ⟨hQ, e1, e2, ec, ecp⟩
  exact ⟨M - 1, (Nat.sub_add_cancel (by omega)).symm, fun i => 1 + t * ξ i, i₀, hnn, hi₀, hQ, e1,
    e2,
    by unfold qp; rw [e1, e2]; linarith [haff t hnn], ec, ecp⟩

private lemma zhf {M N : ℕ} (P : Fin 2 → Fin M → Fin N → ℝ) :
    (Finset.univ.filter fun ji : Fin N × Fin M =>
      0 < qo P 0 ji.1 ji.2 ∧ 0 < qo P 1 ji.1 ji.2).card =
    (Finset.univ.filter fun ij : Fin M × Fin N => 0 < P 0 ij.1 ij.2 ∧ 0 < P 1 ij.1 ij.2).card :=
  card_bij (fun p _ => p.swap) (fun _ h => mem_filter.mpr ⟨Finset.mem_univ _, (mem_filter.mp h).2⟩)
    (fun _ _ _ _ h => Prod.swap_injective h)
    (fun p h => ⟨p.swap, mem_filter.mpr ⟨Finset.mem_univ _, (mem_filter.mp h).2⟩, Prod.swap_swap p⟩)

private lemma ks {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ} (hP : qn P) :
    0 ≤ qp P := by
  by_contra hneg
  have hno : ∀ s : ℕ, ∀ {A B : ℕ} (Q : Fin 2 → Fin A → Fin B → ℝ),
      A + B = s → qn Q → ¬qp Q ≤ qp P := fun s =>
    Nat.strongRecOn (motive := fun s => ∀ {A B : ℕ} (Q : Fin 2 → Fin A → Fin B → ℝ),
      A + B = s → qn Q → ¬qp Q ≤ qp P) s fun s ih {A B} Q hs hQ hle => by
      obtain ⟨R, hR, hRmin⟩ := zfq (kq hQ).1 (kq hQ).2
      have hRl : qp R ≤ qp P := (hRmin Q hQ).trans hle
      have hdrop : ∀ {X Y : ℕ} (U : Fin 2 → Fin X → Fin Y → ℝ), X + Y = s → qn U →
          qp U ≤ qp P → (∀ i, 0 < qg U i) ∧ Function.Injective (qe U) :=
        fun {X Y} U hU' hU hl => ⟨fun i => lt_of_le_of_ne (xj hU i) fun h0 => by
             obtain ⟨m, rfl⟩ : ∃ m, X = m + 1 := ⟨X - 1, (Nat.sub_add_cancel (Fin.pos i)).symm⟩
             rcases vx hU h0.symm with ⟨hD, _, _, _, eG, _, _⟩
             exact ih (m + Y) (by omega) _ rfl hD (eG.symm ▸ hl),
           fun i₁ i₂ hp => by_contra fun hne => by
             have hr : ∀ i, 0 < qg U i := fun i => lt_of_le_of_ne (xj hU i) fun h0 =>
               by
               obtain ⟨m, rfl⟩ : ∃ m, X = m + 1 := ⟨X - 1, (Nat.sub_add_cancel (Fin.pos i)).symm⟩
               rcases vx hU h0.symm with ⟨hD, _, _, _, eG, _, _⟩
               exact ih (m + Y) (by omega) _ rfl hD (eG.symm ▸ hl)
             obtain ⟨m, rfl⟩ : ∃ m, X = m + 1 := ⟨X - 1, (Nat.sub_add_cancel (Fin.pos i₁)).symm⟩
             obtain ⟨D, hD, _, _, _, eG⟩ := zdi hU hne (hr i₁) (hr i₂) hp
             exact ih (m + Y) (by omega) D rfl hD (eG.trans hl)⟩
      rcases hdrop R hs hR hRl with ⟨hrR, hirR⟩
      rcases hdrop (qo R) (add_comm A B ▸ hs) (zv hR)
        ((xy R).2.2.2.symm ▸ hRl) with ⟨hcR, hicR⟩
      obtain ⟨er, ec, hsrP⟩ := zdl hrR hcR hirR hicR; let P' := zg er ec R
      have hP' := kr er ec hR
      have hP'g : qp P' = qp R := (kn er ec R).2.2.2
      have hP'm : ∀ U, qn U → qp P' ≤ qp U := fun U hU => hP'g ▸ hRmin U hU
      have hom : qc P' ∈ Ioo 0 (log 2) ∧ qd P' ∈ Ioo 0 (log 2) ∧
          halfCoordInv (qd P') * halfCoordInv (qc P') < 1 / 2 :=
        by_contra fun hn => by linarith [zgg hP' hn]
      rcases zgv hP' hsrP hP'm (by linarith) hom.1 hom.2.1 hom.2.2
        with ⟨hA2, hB2, hcpos, D, hK, hpot⟩
      have hlam := va (qx hom.2.1) (qx hom.1)
        hom.2.2
      have hmu := kt (qx hom.2.1) (qx hom.1) hom.2.2
      rcases zff hP' hsrP hlam.1 hmu.1 hK with ⟨hru, hcu, _⟩
      have hbd : ∀ {X Y : ℕ} (U : Fin 2 → Fin X → Fin Y → ℝ), X + Y = s → qn U →
          xl U → (∀ V, qn V → qp U ≤ qp V) → qp U ≤ qp P →
          qc U ∈ Ioo 0 (log 2) → qd U ∈ Ioo 0 (log 2) →
          halfCoordInv (qd U) * halfCoordInv (qc U) < 1 / 2 → 2 ≤ X →
          (∀ i j₁ j₂, zr U i j₁ → zr U i j₂ → j₁ = j₂) →
          X + (Finset.univ.filter fun ij : Fin X × Fin Y =>
            0 < U 0 ij.1 ij.2 ∧ 0 < U 1 ij.1 ij.2).card ≤ 3 :=
        fun {X Y} U hU' hU hsrU hmU hlU ox oy oxy hX2 ruU => by_contra fun hgt => by
          obtain ⟨m, rfl, f, i₀, _, hf0, hQt, _, _, hgQ, _, _⟩ :=
            zfn hU hsrU hmU ox oy oxy hX2 ruU (by omega)
          rcases vx hQt (by unfold qg qb; simp [hf0] : qg _ i₀ = 0)
            with ⟨hD, _, _, _, eG, _, _⟩
          exact ih (m + Y) (by omega) _ rfl hD (eG.symm ▸ hgQ.trans hlU)
      rcases xy P' with ⟨t1, t2, _, t4⟩
      have hAk := hbd P' hs hP' hsrP hP'm (hP'g ▸ hRl) hom.1 hom.2.1 hom.2.2 hA2 hru
      have hBk := zhf P' ▸ hbd (qo P') (add_comm A B ▸ hs)
        (zv hP') ⟨hsrP.2.1, hsrP.1, hsrP.2.2.2, hsrP.2.2.1⟩
        (fun U hU => by
          rw [t4, ← (xy U).2.2.2]; exact hP'm _ (zv hU))
        (t4.symm ▸ hP'g ▸ hRl) (t1.symm ▸ hom.2.1) (t2.symm ▸ hom.1)
        (by rw [t1, t2, mul_comm]; exact hom.2.2) hB2 fun j i₁ i₂ => hcu i₁ i₂ j
      obtain ⟨rfl, rfl, hf | hd⟩ :=
        zfo hP' hsrP hom.1 hom.2.1 hom.2.2 hA2 hB2 hcpos hK hpot hAk hBk
      · rcases kl (qs ⟨hom.2.1.1.le, hom.2.1.2.le⟩)
          (qs ⟨hom.1.1.le, hom.1.2.le⟩) hom.2.2.le with ⟨hW, hMW, htrW⟩
        rcases wa (.refl _) (.refl _) hW hMW with ⟨_, htrT, _, _, _⟩
        have hmi : qm P' = halfEnvelopeSurface (qc P') (qd P') := by
          have hP'eq : P' = fun a i j => halfFourAtomPMF (halfCoordInv (qd P'))
              (halfCoordInv (qc P')) (a, 1 - a, i, j) :=
            funext fun a => funext fun i => funext fun j => hf a i j
          have hz := (Prod.mk.inj (Prod.mk.inj (htrT.symm.trans htrW)).2).2
          dsimp only [Equiv.refl_apply] at hz; rwa [← hP'eq] at hz
        rw [qp, hmi, sub_self] at hP'g; linarith
      · rcases zgt (qs ⟨hom.2.1.1.le, hom.2.1.2.le⟩)
          (qs ⟨hom.1.1.le, hom.1.2.le⟩) hom.2.2.le with ⟨hW, hMW, htrW⟩
        rcases wa (Equiv.swap 0 1) (Equiv.swap 0 1) hW hMW with ⟨_, htrT, _, _,
          _⟩
        have hmi : qm P' = halfEnvelopeSurface (qc P') (qd P') := by
          have hP'eq : P' = fun a i j => halfDualFourAtomPMF (halfCoordInv (qd P'))
              (halfCoordInv (qc P')) (a, 1 - a, Equiv.swap 0 1 i, Equiv.swap 0 1 j) :=
            funext fun a => funext fun i => funext fun j => by
              rw [show Equiv.swap (0 : Fin 2) 1 i = 1 - i by fin_cases i <;> rfl,
                  show Equiv.swap (0 : Fin 2) 1 j = 1 - j by fin_cases j <;> rfl]; exact hd a i j
          have hz := (Prod.mk.inj (Prod.mk.inj (htrT.symm.trans htrW)).2).2
          rwa [← hP'eq] at hz
        rw [qp, hmi, sub_self] at hP'g; linarith
  exact hno (M + N) P rfl hP le_rfl

private lemma zha {M N : ℕ} {P : Fin 2 → Fin M → Fin N → ℝ}
    (hP : qn P) (hsr : xl P) (hgap : qp P = 0)
    (hx : qc P ∈ Ioo 0 (log 2)) (hy : qd P ∈ Ioo 0 (log 2))
    (hxy : halfCoordInv (qd P) * halfCoordInv (qc P) < 1 / 2) :
    ∃ (hM : M = 2) (hN : N = 2), (∀ a i j, P a (hM ▸ i) (hN ▸ j) =
          vg (halfCoordInv (qd P)) (halfCoordInv (qc P)) a i j) ∨
      (∀ a i j, P a (hM ▸ i) (hN ▸ j) =
          vt (halfCoordInv (qd P)) (halfCoordInv (qc P)) a i j) := by
  suffices hall : ∀ s : ℕ, ∀ {A B : ℕ} (Q : Fin 2 → Fin A → Fin B → ℝ),
      A + B = s → qn Q → xl Q → qp Q = 0 →
      qc Q ∈ Ioo 0 (log 2) → qd Q ∈ Ioo 0 (log 2) →
      halfCoordInv (qd Q) * halfCoordInv (qc Q) < 1 / 2 →
      ∃ (hA : A = 2) (hB : B = 2), (∀ a i j, Q a (hA ▸ i) (hB ▸ j) =
            vg (halfCoordInv (qd Q)) (halfCoordInv (qc Q)) a i j) ∨
        (∀ a i j, Q a (hA ▸ i) (hB ▸ j) =
            vt (halfCoordInv (qd Q)) (halfCoordInv (qc Q)) a i j) from
    hall (M + N) P rfl hP hsr hgap hx hy hxy
  intro s; induction s using Nat.strongRecOn with | ind s ih => ?_
  intro M N P hs hP hsr hgap hx hy hxy
  rcases zgv hP hsr (fun _ hQ => hgap ▸ ks hQ) hgap.le hx hy hxy
    with ⟨hM2, hN2, hcpos, D, hK, hpot⟩
  have hlam := va (qx hy) (qx hx) hxy
  have hmu := kt (qx hy) (qx hx) hxy
  rcases zff hP hsr hlam.1 hmu.1 hK with ⟨hru, hcu, _⟩
  have hno4 : ∀ {A B : ℕ} (R : Fin 2 → Fin A → Fin B → ℝ) (E : Fin 2 → ℝ) (lr mr : ℝ),
      A + B = s → qn R → xl R → qp R = 0 →
      qc R ∈ Ioo 0 (log 2) → qd R ∈ Ioo 0 (log 2) →
      halfCoordInv (qd R) * halfCoordInv (qc R) < 1 / 2 → 2 ≤ A → (∀ i j, 0 < qb R i j) →
      lr ∈ Ioo 0 1 → mr ∈ Ioo 0 1 → zp R lr mr E →
      (∀ i j₁ j₂, zr R i j₁ → zr R i j₂ → j₁ = j₂) →
      (∀ i₁ i₂ j, zr R i₁ j → zr R i₂ j → i₁ = i₂) →
      A + (Finset.univ.filter fun ij : Fin A × Fin B => 0 < R 0 ij.1 ij.2 ∧ 0 <
        R 1 ij.1 ij.2).card ≤ 3 := by
    intro A B R E lr mr hsR hR hsrR hgR hxR hyR hxyR hA2 hcpR hlr _ hKR hruR hcuR
    by_contra hgt
    obtain ⟨m, rfl, f, i₀, hnn, hf0, hQt, eHc, eHd, hgQ, eCol, eColP⟩ := zfn hR hsrR
      (fun _ hU => hgR ▸ ks hU) hxR hyR hxyR hA2 hruR (by omega)
    let Qt : Fin 2 → Fin (m + 1) → Fin B → ℝ := fun a i j => f i * R a i j
    have hdrop : ∀ n : ℕ, ∀ U : Fin 2 → Fin n → Fin B → ℝ, qn U → (∀ j, 0 < qk U j) →
        StrictMono (qh U) →
        (∀ i₁ i₂, i₁ < i₂ → 0 < qg U i₁ → 0 < qg U i₂ → qe U i₁ < qe U i₂) →
        ∃ (m' : ℕ) (V : Fin 2 → Fin m' → Fin B → ℝ), m' ≤ n ∧ qn V ∧ xl V ∧
          qc V = qc U ∧ qd V = qd U ∧ qp V = qp U ∧ ∀ j, qh V j =
            qh U j := by
      intro n; induction n with
      | zero => intro U hU; exact ((kq hU).1.ne' rfl).elim
      | succ n ihn =>
        intro U hU hcU smC smR
        by_cases hz : ∃ i, qg U i = 0
        · rcases hz with ⟨iz, hiz⟩; rcases vx hU hiz with ⟨hD, d1, d2, _, d4, dc, dcp⟩
          obtain ⟨m', V, hl, hV, srV, v1, v2, v4, vcp⟩ := ihn _ hD (fun j => (dc j).symm ▸ hcU j)
            (by simpa only [funext dcp] using smC) fun _ _ h =>
              smR _ _ (Fin.succAbove_lt_succAbove_iff.mpr h)
          exact ⟨m', V, Nat.le_succ_of_le hl, hV, srV, v1.trans d1, v2.trans d2, v4.trans d4,
            fun j => (vcp j).trans (dcp j)⟩
        · have hrU : ∀ i, 0 < qg U i := fun i => lt_of_le_of_ne (xj hU i) fun h =>
            hz ⟨i, h.symm⟩
          exact ⟨n + 1, U, le_rfl, hU, ⟨hrU, hcU, fun _ _ h => smR _ _ h (hrU _) (hrU _), smC⟩,
            rfl, rfl, rfl, fun _ => rfl⟩
    rcases vx hQt (by unfold qg qb; simp [Qt, hf0] : qg Qt i₀ = 0)
      with ⟨hD, d1, d2, _, d4, dc, dcp⟩
    have hpe : ∀ i, 0 < qg Qt i → qe Qt i = qe R i := fun i hp => by
      have hne : f i ≠ 0 := fun h => by unfold qg qb at hp; simp [Qt, h] at hp
      unfold qe qa qg qb; simp [Qt, ← mul_add, ← mul_sum,
        mul_div_mul_left _ _ hne]
    obtain ⟨m', V, hm', hV, srV, v1, v2, v4, vcp⟩ := hdrop m _ hD
      (fun j => by rw [dc, eCol]; exact hsrR.2.1 j)
      (by simpa only [funext dcp, funext eColP] using hsrR.2.2.2) fun i₁ i₂ h p1 p2 => by
        change qe Qt (i₀.succAbove i₁) < qe Qt (i₀.succAbove i₂)
        rw [hpe _ p1, hpe _ p2]; exact hsrR.2.2.1 (Fin.succAbove_lt_succAbove_iff.mpr h)
    have hHcV := v1.trans (d1.trans eHc); have hHdV := v2.trans (d2.trans eHd)
    obtain ⟨rfl, rfl, hVfd⟩ := ih (m' + B) (by omega) V rfl hV srV
      (v4.trans (d4.trans (le_antisymm (hgR ▸ hgQ) (ks hQt))))
      (hHcV.symm ▸ hxR) (hHdV.symm ▸ hyR) (by rw [hHcV, hHdV]; exact hxyR)
    have hcol0 : ∀ {U : Fin 2 → Fin (m + 1) → Fin 2 → ℝ} {F : Fin 2 → ℝ},
        qn U → xl U → (∀ i j, 0 < qb U i j) → zp U lr mr F →
        (∀ i₁ i₂ j, zr U i₁ j → zr U i₂ j → i₁ = i₂) → qh U 0 = 0 →
        m + 1 + (Finset.univ.filter fun ij : Fin (m + 1) × Fin 2 =>
          0 < U 0 ij.1 ij.2 ∧ 0 < U 1 ij.1 ij.2).card ≤ 3 := by
      intro U F hU srU cpU hKU cuU hq0
      have z10 : ∀ i, U 1 i 0 = 0 := fun i => (sum_eq_zero_iff_of_nonneg fun k _ => hU.1 1 k 0).mp
        ((div_eq_zero_iff.mp hq0).resolve_right (srU.2.1 0).ne') i (Finset.mem_univ i)
      have p00 : ∀ i, 0 < U 0 i 0 := fun i => by
        have := cpU i 0; unfold qb at this; linarith [z10 i]
      have w0 : ∀ i j, 0 < U 0 i j → qb U i j =
          F 0 * qg U i * (1 - qe U i) ^ lr * qk U j * (1 - qh U j) ^ mr :=
        fun i j hp => by
          have := (eq_div_iff (mul_pos (srU.1 i) (srU.2.1 j)).ne').mp ((hKU.2.2.1 i j).2 hp)
          linarith
      have rinj : ∀ {e : ℝ}, 0 < e → ∀ i₁ i₂, (1 - qe U i₁) ^ e = (1 - qe U i₂) ^ e →
          i₁ = i₂ := fun he i₁ i₂ hp => by
        rcases lt_trichotomy i₁ i₂ with h | h | h
        · linarith [rpow_lt_rpow (sub_nonneg.mpr (xf hU i₂).2) (sub_lt_sub_left
            (srU.2.2.1 h) 1) he]
        · exact h
        · linarith [rpow_lt_rpow (sub_nonneg.mpr (xf hU i₁).2) (sub_lt_sub_left
            (srU.2.2.1 h) 1) he]
      let Cp := F 0 * qk U 0 + F 0 * qk U 1 * (1 - qh U 1) ^ mr
      have hC : 0 < Cp := add_pos_of_pos_of_nonneg (mul_pos hKU.1 (srU.2.1 0))
        (mul_nonneg (mul_nonneg hKU.1.le (srU.2.1 1).le)
          (rpow_nonneg (sub_nonneg.mpr (jj hU 1).2) mr))
      have pu : ∀ i₁ i₂, 0 < U 0 i₁ 1 → 0 < U 0 i₂ 1 → i₁ = i₂ := fun i₁ i₂ p1 p2 => by
        have e : ∀ i, 0 < U 0 i 1 → Cp * (1 - qe U i) ^ lr = 1 := fun i hp =>
          mul_left_cancel₀ (srU.1 i).ne' (by
            have r : qg U i = qb U i 0 + qb U i 1 := Fin.sum_univ_two _
            rw [w0 i 0 (p00 i), w0 i 1 hp, hq0, sub_zero, one_rpow] at r; dsimp [Cp]; linarith)
        exact rinj hlr.1 i₁ i₂ (mul_left_cancel₀ hC.ne' ((e i₁ p1).trans (e i₂ p2).symm))
      have zu : ∀ i₁ i₂, U 0 i₁ 1 = 0 → U 0 i₂ 1 = 0 → i₁ = i₂ := fun i₁ i₂ z1 z2 => by
        have e : ∀ i, U 0 i 1 = 0 → (1 - qe U i) ^ (1 - lr) = F 0 * qk U 0 := fun i hz =>
          by
          have h := w0 i 0 (p00 i); rw [hq0, sub_zero, one_rpow, mul_one] at h
          have hw := zx U (srU.1 i); unfold qa at hw; rw [Fin.sum_univ_two, hz,
            add_zero] at hw
          refine (zs (srU.1 i) (pos_of_mul_pos_right (hw ▸ p00 i) (srU.1 i).le)
            (add_sub_cancel lr 1) ?_).symm
          unfold qb at h; rw [z10 i, add_zero, hw] at h; linarith
        exact rinj (sub_pos.mpr hlr.2) i₁ i₂ ((e i₁ z1).trans (e i₂ z2).symm)
      have hle2 : m + 1 ≤ 2 := by_contra fun _ => by
        let f0 : Fin 3 → Fin (m + 1) := fun k => ⟨k.1, by omega⟩
        have ne : ∀ a b, a ≠ b → f0 a ≠ f0 b := fun _ _ h g => h (Fin.ext (Fin.mk.inj g))
        rcases eq_or_lt_of_le (hU.1 0 (f0 0) 1) with za | pa <;>
          rcases eq_or_lt_of_le (hU.1 0 (f0 1) 1) with zb | pb <;>
          rcases eq_or_lt_of_le (hU.1 0 (f0 2) 1) with zc | pc
        · exact ne 0 1 (by omega) (zu _ _ za.symm zb.symm)
        · exact ne 0 1 (by omega) (zu _ _ za.symm zb.symm)
        · exact ne 0 2 (by omega) (zu _ _ za.symm zc.symm)
        · exact ne 1 2 (by omega) (pu _ _ pb pc)
        · exact ne 1 2 (by omega) (zu _ _ zb.symm zc.symm)
        · exact ne 0 2 (by omega) (pu _ _ pa pc)
        · exact ne 0 1 (by omega) (pu _ _ pa pb)
        · exact ne 0 1 (by omega) (pu _ _ pa pb)
      have hk1 : (Finset.univ.filter fun ij : Fin (m + 1) × Fin 2 =>
          0 < U 0 ij.1 ij.2 ∧ 0 < U 1 ij.1 ij.2).card ≤ 1 := card_le_one.mpr fun p hp q hq => by
        have mp := (mem_filter.mp hp).2; have mq := (mem_filter.mp hq).2
        rcases p with ⟨pi, pj⟩; rcases q with ⟨qi, qj⟩; dsimp only at mp mq ⊢
        have ep : pj = 1 := by fin_cases pj <;> [linarith [z10 pi]; rfl]
        have eq : qj = 1 := by fin_cases qj <;> [linarith [z10 qi]; rfl]
        subst ep; subst eq; exact Prod.ext (cuU pi qi 1 mp mq) rfl
      omega
    rcases hVfd with hVf | hVd
    · refine hgt (hcol0 hR hsrR hcpR hKR hcuR ?_)
      rw [← eColP 0, ← dcp 0, ← vcp 0]; unfold qh qf
      simp [show ∀ i : Fin 2, V 1 i 0 = 0 from fun i => by
        fin_cases i <;> simp [hVf 1 _ 0, vg, halfFourAtomPMF]]
    · rcases jb hR hsrR.1 hsrR.2.1 hsrR.2.2.1 hsrR.2.2.2 hKR with ⟨hU, hrU, hcU, sR, sC,
        hKU⟩
      have hq1 : qh R 1 = 1 := by
        rw [← eColP 1, ← dcp 1, ← vcp 1]; refine (div_eq_one_iff_eq (srV.2.1 1).ne').mpr ?_
        rw [zn]; unfold qf; simp [show ∀ i : Fin 2, V 0 i 1 = 0 from fun i => by
          fin_cases i <;> simp [hVd 0 _ 1, vt, halfDualFourAtomPMF]]
      have hcard : (Finset.univ.filter fun ij : Fin (m + 1) × Fin 2 =>
          0 < R 1 (Fin.revPerm ij.1) (Fin.revPerm ij.2) ∧
          0 < R 0 (Fin.revPerm ij.1) (Fin.revPerm ij.2)).card =
          (Finset.univ.filter fun ij : Fin (m + 1) × Fin 2 =>
            0 < R 0 ij.1 ij.2 ∧ 0 < R 1 ij.1 ij.2).card :=
        card_bij (fun p _ => (Fin.revPerm p.1, Fin.revPerm p.2))
          (fun _ h => mem_filter.mpr ⟨Finset.mem_univ _, (mem_filter.mp h).2.symm⟩)
          (fun _ _ _ _ h => Prod.ext (Fin.revPerm.injective (Prod.mk.inj h).1)
            (Fin.revPerm.injective (Prod.mk.inj h).2))
          (fun p h => ⟨(Fin.revPerm p.1, Fin.revPerm p.2), mem_filter.mpr
            ⟨Finset.mem_univ _, by simpa using (mem_filter.mp h).2.symm⟩, by simp⟩)
      refine hgt (hcard ▸ hcol0 hU ⟨hrU, hcU, sR, sC⟩
        (fun i j => by
          simpa only [qb, zg, zq, Fin.revPerm_apply,
            show (1 : Fin 2) - 0 = 1 from rfl, show (1 : Fin 2) - 1 = 0 from rfl, add_comm]
            using hcpR i.rev j.rev) hKU
        (fun _ _ _ a b => Fin.revPerm.injective (hcuR _ _ _ a.symm b.symm)) ?_)
      have z01 : ∀ i, R 0 i 1 = 0 := fun i =>
        (sum_eq_zero_iff_of_nonneg fun k _ => hR.1 0 k 1).mp
          (by have e1 : qf R 1 1 = qk R 1 := (div_eq_one_iff_eq (hsrR.2.1 1).ne').mp hq1
              have e2 := zn R 1; unfold qf at e1 e2; linarith) i (Finset.mem_univ i)
      exact div_eq_zero_iff.mpr (Or.inl (sum_eq_zero fun i _ => z01 i.rev))
  rcases xy P with ⟨t1, t2, _, t4⟩
  exact zfo hP hsr hx hy hxy hM2 hN2 hcpos hK hpot
    (hno4 P D _ _ hs hP hsr hgap hx hy hxy hM2 hcpos hlam hmu hK hru hcu)
    (zhf P ▸ hno4 (qo P) D _ _ (add_comm M N ▸ hs)
      (zv hP) ⟨hsr.2.1, hsr.1, hsr.2.2.2, hsr.2.2.1⟩ (t4.trans hgap)
      (t1.symm ▸ hy) (t2.symm ▸ hx) (by rw [t1, t2, mul_comm]; exact hxy) hN2 (fun j i => hcpos i j)
      hmu hlam (wh hK) (fun j i₁ i₂ => hcu i₁ i₂ j) (fun j₁ j₂ i => hru i j₁ j₂))

/-- Resolution of Conjecture 2 of Csirmaz and Csirmaz (`arXiv:2612.04559v1`, Section 7, p. 24):
for all `α, β ∈ [1 / 2, 1]`, the lower envelope of the Ingleton region `W_{1/2}` at
`(halfCoordMap β, halfCoordMap α)` equals `halfEnvelopeFormula α β`, is attained in `W_{1/2}`, and
whenever `α β ≤ 1 / 2` is realized by the explicit four-atom binary distribution
`halfFourAtomPMF α β`. -/
theorem conjecture_two_half_erasure_envelope :
    ∀ α β : ℝ, α ∈ Icc (1 / 2) 1 → β ∈ Icc (1 / 2) 1 →
      lowerEnvelope halfErasurePMF (halfCoordMap β) (halfCoordMap α) =
        halfEnvelopeFormula α β ∧
      (halfCoordMap β, halfCoordMap α, halfEnvelopeFormula α β) ∈
        ingletonRegion halfErasurePMF ∧
      (α * β ≤ 1 / 2 →
        IsJointPMF (halfFourAtomPMF α β) ∧
        HasBaseMarginal halfErasurePMF (halfFourAtomPMF α β) ∧
        ingletonTriple (halfFourAtomPMF α β) =
          (halfCoordMap β, halfCoordMap α, halfEnvelopeFormula α β)) := by
  intro α β hα hβ; have hmem := hal6 hα hβ
  refine ⟨le_antisymm (csInf_le (zdo _ _ _) hmem) ?_, hmem,
    fun hle => kl hα hβ hle⟩
  refine le_csInf ⟨halfEnvelopeFormula α β, hmem⟩ fun z hz => ?_
  rcases hz with ⟨γ, δ, _, _, P, hP, hM, heq⟩
  rcases wa (Fintype.equivFin γ).symm (Fintype.equivFin δ).symm hP hM
    with ⟨hT, htr, _, _, _⟩
  have hnn := ks hT; unfold qp halfEnvelopeSurface at hnn
  have heq' := htr.symm.trans heq; rcases Prod.mk.inj heq' with ⟨ex, eyz⟩
  rcases Prod.mk.inj eyz with ⟨ey, ez⟩
  rw [ex, ey, ez, xb hα, xb hβ] at hnn; linarith

private lemma qmr {Δ : Type*} [Fintype Δ] (F : Fin 2 × Fin 2 × Δ → ℝ) :
    (∑ q : Fin 2 × Fin 2 × Δ, F q) = ∑ d, ∑ ab : Fin 2 × Fin 2, F (ab.1, ab.2, d) := by
  simp only [Fintype.sum_prod_type]; exact (sum_congr rfl fun _ _ => sum_comm).trans sum_comm

private lemma qfu {γ δ : Type*} {α β : ℝ} {P : Fin 2 × Fin 2 × γ × δ → ℝ}
    (h0 : ∀ a c d, P (a, a, c, d) = 0) {M N : ℕ} (hM : M = 2) (hN : N = 2)
    (eγ : Fin M ≃ γ) (eδ : Fin N ≃ δ)
    (hf : (∀ a (i j : Fin 2), P (a, 1 - a, eγ (hM ▸ i), eδ (hN ▸ j)) = vg α β a i j) ∨
      (∀ a (i j : Fin 2), P (a, 1 - a, eγ (hM ▸ i), eδ (hN ▸ j)) = vt α β a i j)) :
    ∃ (fγ : Fin 2 ≃ γ) (fδ : Fin 2 ≃ δ),
      (∀ a b i j, P (a, b, fγ i, fδ j) = halfFourAtomPMF α β (a, b, i, j)) ∨
      (∀ a b i j, P (a, b, fγ i, fδ j) = halfDualFourAtomPMF α β (a, b, i, j)) := by
  subst hM; subst hN
  have hm : ∀ (sw : Fin 2 ≃ Fin 2) (F : Fin 2 × Fin 2 × Fin 2 × Fin 2 → ℝ),
      (∀ a i j, F (a, a, i, j) = 0) →
      (∀ a i j, P (a, 1 - a, eγ (sw i), eδ (sw j)) = F (a, 1 - a, i, j)) →
      ∀ a b i j, P (a, b, eγ (sw i), eδ (sw j)) = F (a, b, i, j) :=
    fun sw F f0 f1 a b i j => by
      fin_cases a <;> fin_cases b <;>
        [exact (h0 0 _ _).trans (f0 0 i j).symm; exact f1 0 i j;
         exact f1 1 i j; exact (h0 1 _ _).trans (f0 1 i j).symm]
  rcases hf with h4 | hd
  · exact ⟨eγ, eδ, Or.inl (hm (Equiv.refl _) _
      (fun a _ _ => by fin_cases a <;> simp [halfFourAtomPMF]) h4)⟩
  · refine ⟨(Equiv.swap 0 1).trans eγ, (Equiv.swap 0 1).trans eδ,
      Or.inr (hm (Equiv.swap 0 1) _
        (fun a _ _ => by fin_cases a <;> simp [halfDualFourAtomPMF])
        fun a i j => (hd a _ _).trans ?_)⟩
    unfold vt
    have sw1 : ∀ k : Fin 2, 1 - Equiv.swap 0 1 k = k := fun k => by fin_cases k <;> rfl
    rw [sw1 i, sw1 j]

/-- Four-atom rigidity for Conjecture 2: for every `α, β ∈ (1 / 2, 1)` with `α β < 1 / 2` and every
reduced finite extension `P` of `halfErasurePMF` on `Fin 2 × Fin 2 × γ × δ` attaining the lower
envelope `(halfCoordMap β, halfCoordMap α, halfEnvelopeFormula α β)`, the auxiliary alphabets have
size `|γ| = |δ| = 2` and there exist bijections `eγ : Fin 2 ≃ γ` and `eδ : Fin 2 ≃ δ` identifying
`P` strictly with either `halfFourAtomPMF α β` or its `(0, 1) ↔ (1, 0)` dual
`halfDualFourAtomPMF α β`. -/
theorem half_erasure_four_atom_uniqueness {γ δ : Type*} [Fintype γ] [Fintype δ]
    {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1) (hβ : β ∈ Ioo (1 / 2) 1) (hαβ : α * β < 1 / 2)
    {P : Fin 2 × Fin 2 × γ × δ → ℝ} (hP : IsJointPMF P)
    (hM : HasBaseMarginal halfErasurePMF P) (hred : IsReducedExtension P)
    (htr : ingletonTriple P = (halfCoordMap β, halfCoordMap α, halfEnvelopeFormula α β)) :
    ∃ (eγ : Fin 2 ≃ γ) (eδ : Fin 2 ≃ δ),
      (∀ a b i j, P (a, b, eγ i, eδ j) = halfFourAtomPMF α β (a, b, i, j)) ∨
      (∀ a b i j, P (a, b, eγ i, eδ j) = halfDualFourAtomPMF α β (a, b, i, j)) := by
  obtain ⟨M, ⟨eγ₀⟩⟩ : ∃ M, Nonempty (Fin M ≃ γ) := ⟨_, ⟨(Fintype.equivFin γ).symm⟩⟩
  obtain ⟨N, ⟨eδ₀⟩⟩ : ∃ N, Nonempty (Fin N ≃ δ) := ⟨_, ⟨(Fintype.equivFin δ).symm⟩⟩
  rcases wa eγ₀ eδ₀ hP hM with ⟨hT, htrT, hcellT, hraT, hcaT⟩
  rcases hred with ⟨hr_pos, hc_pos, hr_inj, hc_inj⟩
  let T₀ : Fin 2 → Fin M → Fin N → ℝ := fun a i j => P (a, 1 - a, eγ₀ i, eδ₀ j)
  have hre : ∀ i, (∑ q : Fin 2 × Fin 2 × δ, P (q.1, q.2.1, eγ₀ i, q.2.2)) = qg T₀ i := fun i =>
    (qmr fun q => P (q.1, q.2.1, eγ₀ i, q.2.2)).trans
      ((qfe eδ₀ (fun d => ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, eγ₀ i, d))).symm.trans
        (sum_congr rfl fun j _ => hcellT i j))
  have hce : ∀ j, (∑ q : Fin 2 × Fin 2 × γ, P (q.1, q.2.1, q.2.2, eδ₀ j)) = qk T₀ j := fun j =>
    (qmr fun q => P (q.1, q.2.1, q.2.2, eδ₀ j)).trans
      ((qfe eγ₀ (fun c => ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, eδ₀ j))).symm.trans
        (sum_congr rfl fun i _ => hcellT i j))
  obtain ⟨er, ec, hsr⟩ := zdl (P := T₀) (fun i => by rw [← hre i]; exact hr_pos (eγ₀ i))
    (fun j => by rw [← hce j]; exact hc_pos (eδ₀ j))
    (fun i₁ i₂ (h : qe T₀ i₁ = qe T₀ i₂) => eγ₀.injective (hr_inj (eγ₀ i₁) (eγ₀ i₂)
      (by unfold qe at h; rwa [← hraT 1 i₁, ← hraT 1 i₂, ← hre i₁, ← hre i₂] at h)))
    (fun j₁ j₂ (h : qh T₀ j₁ = qh T₀ j₂) => eδ₀.injective (hc_inj (eδ₀ j₁) (eδ₀ j₂)
      (by unfold qh at h; rwa [← hcaT 1 j₁, ← hcaT 1 j₂, ← hce j₁, ← hce j₂] at h)))
  rcases kn er ec T₀ with ⟨eHc, eHd, eMI, _⟩
  rcases Prod.mk.inj (htrT.symm.trans htr) with ⟨tx, tyz⟩; rcases Prod.mk.inj tyz with ⟨ty, tz⟩
  let S := zg er ec T₀
  have hS : qn S := kr er ec hT
  have hioo : ∀ {u}, u ∈ Ioo (1 / 2 : ℝ) 1 → halfCoordMap u ∈ Ioo 0 (log 2) := fun hu => by
    rw [← ka, ← xx]
    exact ⟨xi ⟨le_rfl, by norm_num⟩ ⟨hu.1.le, hu.2.le⟩ hu.1,
      xi ⟨hu.1.le, hu.2.le⟩ ⟨by norm_num, le_rfl⟩ hu.2⟩
  have iα : halfCoordInv (qd S) = α := by rw [eHd.trans ty, xb ⟨hα.1.le, hα.2.le⟩]
  have iβ : halfCoordInv (qc S) = β := by rw [eHc.trans tx, xb ⟨hβ.1.le, hβ.2.le⟩]
  obtain ⟨hM2, hN2, hf⟩ := zha (P := S) hS hsr
    (by unfold qp halfEnvelopeSurface; rw [eMI, tz, iα, iβ, sub_self])
    (by rw [eHc, tx]; exact hioo hβ) (by rw [eHd, ty]; exact hioo hα) (by rwa [iα, iβ])
  rw [iα, iβ] at hf
  exact qfu (zfs (P := P) hP hM) hM2 hN2 (er.trans eγ₀) (ec.trans eδ₀) hf

/-- Exact three-dimensional description of the half-erasure Ingleton region `W_{1/2}`:
`W_{1/2} = {(x, y, z) | x, y ∈ [0, log 2] ∧ halfEnvelopeSurface x y ≤ z}`, and in particular
`W_{1/2}` is closed in `ℝ³` and not convex. -/
theorem half_erasure_ingleton_region_closed_nonconvex :
    ingletonRegion halfErasurePMF =
      {t : ℝ × ℝ × ℝ |
        t.1 ∈ Icc 0 (Real.log 2) ∧ t.2.1 ∈ Icc 0 (Real.log 2) ∧
          halfEnvelopeSurface t.1 t.2.1 ≤ t.2.2} ∧
    IsClosed (ingletonRegion halfErasurePMF) ∧
    ¬ Convex ℝ (ingletonRegion halfErasurePMF) := by
  have heq : ingletonRegion halfErasurePMF = {t : ℝ × ℝ × ℝ |
        t.1 ∈ Icc 0 (log 2) ∧ t.2.1 ∈ Icc 0 (log 2) ∧ halfEnvelopeSurface t.1 t.2.1 ≤ t.2.2} := by
    ext ⟨x, y, z⟩; simp only [mem_ofPred]
    constructor
    · intro h
      rcases h with ⟨γ, δ, _, _, P, hP, hM, htr⟩
      rcases wa (Fintype.equivFin γ).symm (Fintype.equivFin δ).symm hP hM
        with ⟨hT, htrT, _, _, _⟩
      rcases Prod.mk.inj (htrT.symm.trans htr) with ⟨rfl, eyz⟩
      rcases Prod.mk.inj eyz with ⟨rfl, rfl⟩; have hnn := ks hT; unfold qp at hnn
      exact ⟨wj hT, vz hT, by linarith⟩
    · rintro ⟨hx, hy, hz⟩
      rcases conjecture_two_half_erasure_envelope (halfCoordInv y) (halfCoordInv x)
        (qs hy) (qs hx) with ⟨_, hmem, _⟩
      rw [zm hx, zm hy] at hmem; exact wg hmem hz
  refine ⟨heq, ?_, ?_⟩
  · rw [heq]
    set B : Set (ℝ × ℝ × ℝ) := {t | t.1 ∈ Icc 0 (log 2) ∧ t.2.1 ∈ Icc 0 (log 2)}
    have hB : IsClosed B := (isClosed_Icc.preimage continuous_fst).inter
        (isClosed_Icc.preimage (continuous_fst.comp continuous_snd))
    rw [isClosed_iff_clusterPt]; intro t hcl
    have htB : t ∈ B := hB.closure_subset (mem_closure_iff_clusterPt.mpr
      (hcl.mono (Filter.principal_mono.mpr fun _ h => ⟨h.1, h.2.1⟩)))
    refine ⟨htB.1, htB.2, ?_⟩
    have hc : ContinuousWithinAt (fun r : ℝ × ℝ × ℝ => r.2.2 - halfEnvelopeSurface r.1 r.2.1)
        B t := ((continuous_snd.comp continuous_snd).continuousWithinAt).sub
      (ContinuousWithinAt.comp (f := fun r : ℝ × ℝ × ℝ => (r.1, r.2.1))
        (ke (t.1, t.2.1) htB)
        (continuousWithinAt_fst.prodMk (continuous_fst.comp continuous_snd).continuousWithinAt)
        fun _ h => ⟨h.1, h.2⟩)
    by_contra hlt
    have hev := eventually_nhdsWithin_iff.mp
      (hc.eventually (Iio_mem_nhds (sub_neg.mpr (lt_of_not_ge hlt))))
    obtain ⟨r, hr1, hr2⟩ := clusterPt_iff_nonempty.mp hcl hev (Filter.mem_principal_self _)
    linarith [hr1 ⟨hr2.1, hr2.2.1⟩, hr2.2.2]
  · intro hconv
    have hlog2 : 0 < log 2 := log_pos (by norm_num)
    have hv1 : halfEnvelopeSurface (log 2) 0 = 0 := by
      unfold halfEnvelopeSurface
      rw [vn, vi,
        vv ⟨by norm_num, le_rfl⟩, xx, sub_self]
    have hm1 : (log 2, (0 : ℝ), (0 : ℝ)) ∈ ingletonRegion halfErasurePMF := by
      rw [heq]; exact ⟨⟨hlog2.le, le_rfl⟩, ⟨le_rfl, hlog2.le⟩, hv1.le⟩
    have hm2 : ((0 : ℝ), log 2, (0 : ℝ)) ∈ ingletonRegion halfErasurePMF := wv hm1
    have hmid := hconv hm1 hm2 (show (0 : ℝ) ≤ 1 / 2 by norm_num)
      (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
    rw [heq] at hmid
    simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, mul_zero, add_zero, zero_add,
      mem_ofPred, show (1 / 2 : ℝ) * log 2 = log 2 / 2 by ring] at hmid
    linarith [hmid.2.2, hal4]

end HalfTableKKTAndConjectureTwo

/-! ## Stabilization, Conjecture 3, maximum gap, and Section 9 dichotomy and non-stabilization -/

section StabilizationAndSectionNine

open Filter Real Set
open Finset hiding Icc Ico Ioc Ioo Ici Ioi mem_univ

private lemma qca {ι : Type*} [Fintype ι] {f : ι → ℝ} (hf : ∀ i, 0 ≤ f i)
    {i₁ i₂ : ι} (hne : i₁ ≠ i₂) : f i₁ + f i₂ ≤ ∑ i, f i := by
  let e := Fintype.equivFin ι; have hne' : e i₁ ≠ e i₂ := fun h => hne (e.injective h)
  have hsum : ∑ i, f i = ∑ k, f (e.symm k) := Fintype.sum_equiv e f (fun k => f (e.symm k)) fun i =>
    by simp
  rw [hsum]
  have hle : ∑ k, ((if k = e i₁ then f i₁ else 0) + (if k = e i₂ then f i₂ else 0)) ≤
      ∑ k, f (e.symm k) := sum_le_sum fun k _ => by
    by_cases h1 : k = e i₁
    · subst h1; simp [hne']
    · by_cases h2 : k = e i₂
      · subst h2; simp [h1]
      · simp [h1, h2, hf _]
  simpa only [sum_add_distrib, sum_ite_eq', Finset.mem_univ, if_true] using hle

private lemma zbj {ι : Type*} [Fintype ι] {f : ι → ℝ} (hf : ∀ i, 0 ≤ f i)
    (hs : ∑ i, f i ≤ 1) :
    entropyTerm (∑ i, f i) ≤ ∑ i, entropyTerm (f i) := by
  set s := ∑ i, f i; rcases eq_or_lt_of_le (sum_nonneg fun i _ => hf i) with h0 | hsp
  · have hs0 : s = 0 := h0.symm; rw [hs0, qt]
    exact sum_nonneg fun i _ => kc (hf i) ((single_le_sum (fun j _ =>
      hf j) (Finset.mem_univ i)).trans hs)
  · have hpt : ∀ i, f i * (-log s) ≤ entropyTerm (f i) := fun i => by
      rcases eq_or_lt_of_le (hf i) with hi0 | hip
      · simp [← hi0, qt]
      · have hle : f i ≤ s := single_le_sum (fun j _ => hf j) (Finset.mem_univ i)
        unfold entropyTerm; have hlg : log (f i) ≤ log s := log_le_log hip hle; nlinarith
    calc entropyTerm s = (∑ i, f i) * (-log s) := by unfold entropyTerm; ring
      _ = ∑ i, f i * (-log s) := sum_mul _ _ _
      _ ≤ ∑ i, entropyTerm (f i) := sum_le_sum fun i _ => hpt i

private lemma zgn {ι : Type*} [Fintype ι] {f : ι → ℝ}
    (hf : ∀ i, 0 ≤ f i) (heq : entropyTerm (∑ i, f i) = ∑ i, entropyTerm (f i))
    {i₁ i₂ : ι} (h1 : 0 < f i₁) (h2 : 0 < f i₂) : i₁ = i₂ := by
  by_contra hne
  set s := ∑ i, f i
  have hlt1 : f i₁ < s := by
    have hsub : f i₁ + f i₂ ≤ s := qca hf hne; linarith
  have hsp : 0 < s := lt_trans h1 hlt1
  have hpt : ∀ i, f i * (-log s) ≤ entropyTerm (f i) := fun i => by
    rcases eq_or_lt_of_le (hf i) with hi0 | hip
    · simp [← hi0, qt]
    · have hlg := log_le_log hip (single_le_sum (fun j _ => hf j) (Finset.mem_univ i))
      unfold entropyTerm; nlinarith
  have hstr : f i₁ * (-log s) < entropyTerm (f i₁) := by
    have hlg := log_lt_log h1 hlt1; unfold entropyTerm; nlinarith
  have hsum_lt : ∑ i, f i * (-log s) < ∑ i, entropyTerm (f i) :=
    sum_lt_sum (fun i _ => hpt i) ⟨i₁, Finset.mem_univ i₁, hstr⟩
  have hlhs : (∑ i, f i * (-log s)) = entropyTerm s := by rw [← sum_mul]; unfold entropyTerm; ring
  linarith

private lemma zee {ι κ : Type*} [Fintype ι] [Fintype κ]
    {W : ι × κ → ℝ} (hW : IsJointPMF W) :
    shannonEntropy (fun k : κ => ∑ i : ι, W (i, k)) ≤ shannonEntropy W := by
  unfold shannonEntropy; rw [Fintype.sum_prod_type, sum_comm]
  refine sum_le_sum fun k _ => zbj (fun i => hW.1 (i, k)) ?_
  calc ∑ i : ι, W (i, k)
      ≤ ∑ k' : κ, ∑ i : ι, W (i, k') :=
        single_le_sum (fun k' _ => sum_nonneg fun i _ => hW.1 (i, k'))
          (Finset.mem_univ k)
    _ = 1 := by rw [sum_comm, ← Fintype.sum_prod_type, hW.2]

private lemma zer {α β : Type*} [Fintype α] [Fintype β]
    {Q : α × β → ℝ} (hQ : IsJointPMF Q) : IsJointPMF (firstMarginal Q) :=
  ⟨fun a => sum_nonneg fun b _ => hQ.1 (a, b),
    by unfold firstMarginal; rw [← Fintype.sum_prod_type, hQ.2]⟩

private lemma zet {α γ δ : Type*} [Fintype α] [Fintype γ] [Fintype δ]
    (R : α × γ × δ → ℝ) :
    (shannonEntropy (fun ac : α × γ => ∑ d : δ, R (ac.1, ac.2, d)) -
        shannonEntropy (fun c : γ => ∑ ad : α × δ, R (ad.1, c, ad.2))) +
      (shannonEntropy (fun ad : α × δ => ∑ c : γ, R (ad.1, c, ad.2)) -
        shannonEntropy (fun d : δ => ∑ ac : α × γ, R (ac.1, ac.2, d))) +
      mutualInfo (fun cd : γ × δ => ∑ a : α, R (a, cd.1, cd.2)) -
      shannonEntropy (fun a : α => ∑ cd : γ × δ, R (a, cd.1, cd.2)) =
    condMutualInfo (fun cda : γ × δ × α => R (cda.2.2, cda.1, cda.2.1)) +
      (shannonEntropy R - shannonEntropy (fun cd : γ × δ => ∑ a : α, R (a, cd.1, cd.2))) := by
  unfold mutualInfo condMutualInfo
  have e1 : shannonEntropy (fun ca : γ × α => ∑ d : δ, R (ca.2, ca.1, d)) =
      shannonEntropy (fun ac : α × γ => ∑ d : δ, R (ac.1, ac.2, d)) :=
    zt (Equiv.prodComm γ α) (fun ac : α × γ => ∑ d : δ, R (ac.1, ac.2, d))
  have e2 : shannonEntropy (fun da : δ × α => ∑ c : γ, R (da.2, c, da.1)) =
      shannonEntropy (fun ad : α × δ => ∑ c : γ, R (ad.1, c, ad.2)) :=
    zt (Equiv.prodComm δ α) (fun ad : α × δ => ∑ c : γ, R (ad.1, c, ad.2))
  have e3 : shannonEntropy (fun cda : γ × δ × α => R (cda.2.2, cda.1, cda.2.1)) =
      shannonEntropy R :=
    zt
      { toFun := fun q : γ × δ × α => (q.2.2, q.1, q.2.1)
        invFun := fun p : α × γ × δ => (p.2.1, p.2.2, p.1)
        left_inv := fun _ => rfl
        right_inv := fun _ => rfl } R
  have e4 : (fun c : γ => ∑ d : δ, ∑ a : α, R (a, c, d)) =
      fun c : γ => ∑ ad : α × δ, R (ad.1, c, ad.2) :=
    funext fun c => sum_comm.trans
      (Fintype.sum_prod_type (fun ad : α × δ => R (ad.1, c, ad.2))).symm
  have e5 : (fun d : δ => ∑ c : γ, ∑ a : α, R (a, c, d)) =
      fun d : δ => ∑ ac : α × γ, R (ac.1, ac.2, d) :=
    funext fun d => sum_comm.trans
      (Fintype.sum_prod_type (fun ac : α × γ => R (ac.1, ac.2, d))).symm
  rw [e1, e2, e3, e4, e5]; ring

private lemma zed {α β : Type} [Fintype α] [Fintype β]
    {Q : α × β → ℝ} (hQ : IsJointPMF Q) (hdet : IsMutuallyDeterministic Q)
    {t : ℝ × ℝ × ℝ} (ht : t ∈ ingletonRegion Q) :
    t.1 ∈ Icc 0 (shannonEntropy (firstMarginal Q)) ∧
    t.2.1 ∈ Icc 0 (shannonEntropy (firstMarginal Q)) ∧
    max 0 (shannonEntropy (firstMarginal Q) - t.1 - t.2.1) ≤ t.2.2 := by
  have hnn := xs ht; have hmi := vp hQ.1 hdet
  rcases ht with ⟨γ, δ, _, _, P, hP, hM, rfl⟩
  have hside : ∀ {Γ Δ : Type} [Fintype Γ] [Fintype Δ] (F : α × β × Γ × Δ → ℝ),
      IsJointPMF F → (∀ ab, (∑ g, ∑ d, F (ab.1, ab.2, g, d)) = Q ab) →
      condMutualInfo (fun abg : α × β × Γ => ∑ d, F (abg.1, abg.2.1, abg.2.2, d)) ≤
        shannonEntropy (firstMarginal Q) ∧
      condMutualInfo (fun abg : α × β × Γ => ∑ d, F (abg.1, abg.2.1, abg.2.2, d)) =
        shannonEntropy (fun ag : α × Γ => ∑ d, ∑ b, F (ag.1, b, ag.2, d)) -
          shannonEntropy (fun g : Γ => ∑ ad : α × Δ, ∑ b, F (ad.1, b, g, ad.2)) := by
    intro Γ Δ _ _ F hF hFM
    have hT : IsJointPMF (fun abg : α × β × Γ => ∑ d, F (abg.1, abg.2.1, abg.2.2, d)) :=
      ⟨fun _ => sum_nonneg fun _ _ => hF.1 _, by rw [← zk, zo, hF.2]⟩
    have hm : (fun ab => ∑ g, ∑ d, F (ab.1, ab.2, g, d)) = Q := funext hFM
    exact ⟨by simpa [hm, hmi] using zgr hT (hm.symm ▸ hdet),
      (kz hT.1 (hm.symm ▸ hdet)).trans (congrArg₂ Sub.sub
        (congrArg shannonEntropy (funext fun _ => sum_comm))
        (congrArg shannonEntropy (funext fun _ => by
          simp_rw [Fintype.sum_prod_type]; exact sum_congr rfl fun _ _ => sum_comm)))⟩
  rcases hside P hP fun ab => (Fintype.sum_prod_type _).symm.trans (hM ab) with ⟨hx_le, hxc⟩
  rcases hside (fun q => P (q.1, q.2.1, q.2.2.2, q.2.2.1)) ⟨fun _ => hP.1 _, by
      rw [← zo, show (∑ a, ∑ b, ∑ d, ∑ c, P (a, b, c, d)) = _ from
        sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_comm, zo, hP.2]⟩
    fun ab => sum_comm.trans ((Fintype.sum_prod_type _).symm.trans (hM ab)) with ⟨hy_le, hyd⟩
  let R (q : α × γ × δ) := ∑ b, P (q.1, b, q.2.1, q.2.2)
  have hR : IsJointPMF R := ⟨fun _ => sum_nonneg fun _ _ => hP.1 _, by
    rw [← zk, show (∑ a, ∑ c, ∑ d, ∑ b, P (a, b, c, d)) = ∑ a, ∑ b, ∑ c, ∑ d, P (a, b, c, d)
      from sum_congr rfl fun _ _ => (sum_congr rfl fun _ _ => sum_comm).trans sum_comm,
      zo, hP.2]⟩
  let cyc : γ × δ × α ≃ α × γ × δ :=
    ⟨fun q => (q.2.2, q.1, q.2.1), fun p => (p.2.1, p.2.2, p.1), fun _ => rfl, fun _ => rfl⟩
  have hid := zet R
  rw [show (fun a => ∑ cd : γ × δ, R (a, cd.1, cd.2)) = firstMarginal Q from funext fun a =>
    sum_comm.trans (sum_congr rfl fun b _ => hM (a, b))] at hid
  refine ⟨⟨hnn.1, hx_le⟩, ⟨hnn.2.1, hy_le⟩, max_le hnn.2.2 ?_⟩
  change shannonEntropy (firstMarginal Q) -
    condMutualInfo (fun q : α × β × γ => ∑ d, P (q.1, q.2.1, q.2.2, d)) -
    condMutualInfo (fun q : α × β × δ => ∑ c, P (q.1, q.2.1, c, q.2.2)) ≤
    mutualInfo (fun cd : γ × δ => ∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2))
  rw [hxc, hyd, show (fun cd : γ × δ => ∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2)) =
    fun cd : γ × δ => ∑ a, R (a, cd.1, cd.2) from funext fun cd =>
      Fintype.sum_prod_type fun ab : α × β => P (ab.1, ab.2, cd.1, cd.2)]
  have hle : shannonEntropy (fun cd : γ × δ => ∑ a, R (a, cd.1, cd.2)) ≤ shannonEntropy R :=
    zee hR
  have hcn : 0 ≤ condMutualInfo (fun cda : γ × δ × α => R (cda.2.2, cda.1, cda.2.1)) :=
    wf ⟨fun _ => hR.1 _, (Fintype.sum_equiv cyc (R ∘ cyc) R fun _ => rfl).trans hR.2⟩
  have ec1 : (fun ac : α × γ => ∑ d, R (ac.1, ac.2, d)) =
      fun ac => ∑ d, ∑ b, P (ac.1, b, ac.2, d) := rfl
  have ec2 : (fun ad : α × δ => ∑ c, R (ad.1, c, ad.2)) =
      fun ad => ∑ c, ∑ b, P (ad.1, b, c, ad.2) := rfl
  rw [ec1, ec2] at hid
  simp only [R, show ∀ a c, (∑ d, ∑ b, P (a, b, c, d)) = ∑ b, ∑ d, P (a, b, c, d) from
      fun _ _ => sum_comm,
    show ∀ a d, (∑ c, ∑ b, P (a, b, c, d)) = ∑ b, ∑ c, P (a, b, c, d) from
      fun _ _ => sum_comm] at hid ⊢
  linarith

private lemma zfz {α₁ β₁ α₂ β₂ : Type} [Fintype α₁] [Fintype β₁]
    [Fintype α₂] [Fintype β₂] {Q₁ : α₁ × β₁ → ℝ} {Q₂ : α₂ × β₂ → ℝ} {x₁ y₁ z₁ x₂ y₂ z₂ : ℝ}
    (h₁ : (x₁, y₁, z₁) ∈ ingletonRegion Q₁) (h₂ : (x₂, y₂, z₂) ∈ ingletonRegion Q₂) :
    (x₁ + x₂, y₁ + y₂, z₁ + z₂) ∈
      ingletonRegion (fun ab : (α₁ × α₂) × (β₁ × β₂) => Q₁ (ab.1.1, ab.2.1) * Q₂ (ab.1.2,
        ab.2.2)) := by
  rcases h₁ with ⟨γ₁, δ₁, _, _, P₁, hP₁, hM₁, e₁⟩; rcases h₂ with ⟨γ₂, δ₂, _, _, P₂, hP₂, hM₂, e₂⟩
  rcases Prod.mk.inj e₁ with ⟨rfl, t₁⟩; rcases Prod.mk.inj t₁ with ⟨rfl, rfl⟩
  rcases Prod.mk.inj e₂ with ⟨rfl, t₂⟩; rcases Prod.mk.inj t₂ with ⟨rfl, rfl⟩
  rcases kx hP₁ with ⟨hTc₁, hTd₁, hW₁⟩
  rcases kx hP₂ with ⟨hTc₂, hTd₂, hW₂⟩
  let P : (α₁ × α₂) × (β₁ × β₂) × (γ₁ × γ₂) × (δ₁ × δ₂) → ℝ :=
    fun ω => P₁ (ω.1.1, ω.2.1.1, ω.2.2.1.1, ω.2.2.2.1) * P₂ (ω.1.2, ω.2.1.2, ω.2.2.1.2, ω.2.2.2.2)
  have hpr : ∀ {ι₁ ι₂ κ₁ κ₂ : Type} [Fintype ι₁] [Fintype ι₂] [Fintype κ₁] [Fintype κ₂]
      (f : ι₁ × κ₁ → ℝ) (g : ι₂ × κ₂ → ℝ), IsJointPMF f → IsJointPMF g →
      shannonEntropy (fun p : (ι₁ × ι₂) × (κ₁ × κ₂) => f (p.1.1, p.2.1) * g (p.1.2, p.2.2)) =
        shannonEntropy f + shannonEntropy g := fun f g hf hg =>
    (zt (Equiv.prodProdProdComm _ _ _ _) (fun r => f r.1 * g r.2)).trans
      (xq hf hg)
  have hcmi : ∀ {Γ₁ Γ₂ : Type} [Fintype Γ₁] [Fintype Γ₂] (T₁ : α₁ × β₁ × Γ₁ → ℝ)
      (T₂ : α₂ × β₂ × Γ₂ → ℝ), IsJointPMF T₁ → IsJointPMF T₂ →
      condMutualInfo (fun q : (α₁ × α₂) × (β₁ × β₂) × (Γ₁ × Γ₂) =>
        T₁ (q.1.1, q.2.1.1, q.2.2.1) * T₂ (q.1.2, q.2.1.2, q.2.2.2)) =
      condMutualInfo T₁ + condMutualInfo T₂ := fun {Γ₁ Γ₂} _ _ T₁ T₂ h1 h2 => by
    unfold condMutualInfo; simp_rw [Fintype.sum_prod_type, ← mul_sum, ← sum_mul]
    rw [hpr (fun ac => ∑ b, T₁ (ac.1, b, ac.2)) (fun ac => ∑ b, T₂ (ac.1, b, ac.2))
          ⟨fun _ => sum_nonneg fun _ _ => h1.1 _,
            by
              rw [Fintype.sum_prod_type]; simp_rw [sum_comm (f := fun c b => T₁ (_, b, c))]
              rw [zk, h1.2]⟩
          ⟨fun _ => sum_nonneg fun _ _ => h2.1 _,
            by
              rw [Fintype.sum_prod_type]; simp_rw [sum_comm (f := fun c b => T₂ (_, b, c))]
              rw [zk, h2.2]⟩,
        hpr (fun bc => ∑ a, T₁ (a, bc.1, bc.2)) (fun bc => ∑ a, T₂ (a, bc.1, bc.2))
          ⟨fun _ => sum_nonneg fun _ _ => h1.1 _,
            by
              rw [Fintype.sum_prod_type]; simp_rw [sum_comm (f := fun c a => T₁ (a, _, c))]
              rw [sum_comm, zk, h1.2]⟩
          ⟨fun _ => sum_nonneg fun _ _ => h2.1 _,
            by
              rw [Fintype.sum_prod_type]; simp_rw [sum_comm (f := fun c a => T₂ (a, _, c))]
              rw [sum_comm, zk, h2.2]⟩,
        show shannonEntropy (fun q : (α₁ × α₂) × (β₁ × β₂) × (Γ₁ × Γ₂) =>
            T₁ (q.1.1, q.2.1.1, q.2.2.1) * T₂ (q.1.2, q.2.1.2, q.2.2.2)) =
            shannonEntropy T₁ + shannonEntropy T₂ from
          (zt (⟨fun q => ((q.1.1, q.2.1.1, q.2.2.1), (q.1.2, q.2.1.2, q.2.2.2)),
              fun p => ((p.1.1, p.2.1), (p.1.2.1, p.2.2.1), (p.1.2.2, p.2.2.2)),
              fun _ => rfl, fun _ => rfl⟩ : _ ≃ _)
            (fun r => T₁ r.1 * T₂ r.2)).trans (xq h1 h2),
        show shannonEntropy (fun c : Γ₁ × Γ₂ =>
            ∑ a, ∑ a', (∑ b, T₁ (a, b, c.1)) * ∑ b', T₂ (a', b', c.2)) =
            shannonEntropy (fun c => ∑ a, ∑ b, T₁ (a, b, c)) +
              shannonEntropy (fun c => ∑ a, ∑ b, T₂ (a, b, c)) by
          rw [show (fun c : Γ₁ × Γ₂ =>
              ∑ a, ∑ a', (∑ b, T₁ (a, b, c.1)) * ∑ b', T₂ (a', b', c.2)) =
              fun c => (∑ a, ∑ b, T₁ (a, b, c.1)) * ∑ a', ∑ b', T₂ (a', b', c.2) from
            funext fun _ => (sum_congr rfl fun _ _ => (mul_sum _ _ _).symm).trans
              (sum_mul _ _ _).symm]
          exact xq (P := fun c => ∑ a, ∑ b, T₁ (a, b, c))
            (R := fun c => ∑ a, ∑ b, T₂ (a, b, c))
            ⟨fun _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => h1.1 _, by
              rw [sum_comm, show (∑ a, ∑ c, ∑ b, T₁ (a, b, c)) = _ from
                sum_congr rfl fun _ _ => sum_comm, zk, h1.2]⟩
            ⟨fun _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => h2.1 _, by
              rw [sum_comm, show (∑ a, ∑ c, ∑ b, T₂ (a, b, c)) = _ from
                sum_congr rfl fun _ _ => sum_comm, zk, h2.2]⟩]
    have p1 : (fun c => ∑ a, ∑ b, T₁ (a, b, c)) = fun c => ∑ ab : α₁ × β₁, T₁ (ab.1, ab.2, c) :=
      funext fun c => (Fintype.sum_prod_type fun ab : α₁ × β₁ => T₁ (ab.1, ab.2, c)).symm
    have p2 : (fun c => ∑ a, ∑ b, T₂ (a, b, c)) = fun c => ∑ ab : α₂ × β₂, T₂ (ab.1, ab.2, c) :=
      funext fun c => (Fintype.sum_prod_type fun ab : α₂ × β₂ => T₂ (ab.1, ab.2, c)).symm
    rw [p1, p2]; ring
  refine ⟨_, _, inferInstance, inferInstance, P, ⟨fun _ => mul_nonneg (hP₁.1 _) (hP₂.1 _), ?_⟩,
    fun ab => by
      have m1 := (Fintype.sum_prod_type _).symm.trans (hM₁ (ab.1.1, ab.2.1))
      have m2 := (Fintype.sum_prod_type _).symm.trans (hM₂ (ab.1.2, ab.2.2))
      simp only [P, Fintype.sum_prod_type, ← mul_sum, ← sum_mul, m1, m2],
    ?_⟩
  · have h1 := hP₁.2; have h2 := hP₂.2; rw [← zo] at h1 h2 ⊢
    simp only [P, Fintype.sum_prod_type, ← mul_sum, ← sum_mul]; rw [h2, mul_one, h1]
  · unfold ingletonTriple; refine Prod.ext ?_ (Prod.ext ?_ ?_)
    · simp_rw [P, Fintype.sum_prod_type, ← mul_sum, ← sum_mul]
      exact hcmi (fun q => ∑ d, P₁ (q.1, q.2.1, q.2.2, d))
        (fun q => ∑ d, P₂ (q.1, q.2.1, q.2.2, d)) hTc₁ hTc₂
    · simp_rw [P, Fintype.sum_prod_type, ← mul_sum, ← sum_mul]
      exact hcmi (fun q => ∑ c, P₁ (q.1, q.2.1, c, q.2.2))
        (fun q => ∑ c, P₂ (q.1, q.2.1, c, q.2.2)) hTd₁ hTd₂
    · have hW' : (fun cd : (γ₁ × γ₂) × (δ₁ × δ₂) =>
        ∑ ab : (α₁ × α₂) × (β₁ × β₂), P (ab.1, ab.2, cd.1,
        cd.2)) =
          fun cd => (∑ ab : α₁ × β₁, P₁ (ab.1, ab.2, cd.1.1, cd.2.1)) *
            ∑ ab : α₂ × β₂, P₂ (ab.1, ab.2, cd.1.2, cd.2.2) := by
        ext ⟨⟨_, _⟩, ⟨_, _⟩⟩; simp only [P, Fintype.sum_prod_type, ← mul_sum, ← sum_mul]
      dsimp only; rw [hW']; unfold mutualInfo
      have e1 : (fun c : γ₁ × γ₂ => ∑ d : δ₁ × δ₂,
          (∑ ab : α₁ × β₁, P₁ (ab.1, ab.2, c.1, d.1)) *
            ∑ ab : α₂ × β₂, P₂ (ab.1, ab.2, c.2, d.2)) =
          fun c => (∑ d, ∑ ab : α₁ × β₁, P₁ (ab.1, ab.2, c.1, d)) *
            ∑ d, ∑ ab : α₂ × β₂, P₂ (ab.1, ab.2, c.2, d) :=
        funext fun _ => by simp only [Fintype.sum_prod_type, ← mul_sum, ← sum_mul]
      have e2 : (fun d : δ₁ × δ₂ => ∑ c : γ₁ × γ₂,
          (∑ ab : α₁ × β₁, P₁ (ab.1, ab.2, c.1, d.1)) *
            ∑ ab : α₂ × β₂, P₂ (ab.1, ab.2, c.2, d.2)) =
          fun d => (∑ c, ∑ ab : α₁ × β₁, P₁ (ab.1, ab.2, c, d.1)) *
            ∑ c, ∑ ab : α₂ × β₂, P₂ (ab.1, ab.2, c, d.2) :=
        funext fun _ => by simp only [Fintype.sum_prod_type, ← mul_sum, ← sum_mul]
      rw [e1, e2, hpr _ _ hW₁ hW₂,
        xq (P := fun c => ∑ d, ∑ ab : α₁ × β₁, P₁ (ab.1, ab.2, c, d))
          (R := fun c => ∑ d, ∑ ab : α₂ × β₂, P₂ (ab.1, ab.2, c, d))
          ⟨fun c => sum_nonneg fun d _ => hW₁.1 (c, d),
            (Fintype.sum_prod_type fun q : γ₁ × δ₁ =>
              ∑ ab : α₁ × β₁, P₁ (ab.1, ab.2, q.1, q.2)).symm.trans hW₁.2⟩
          ⟨fun c => sum_nonneg fun d _ => hW₂.1 (c, d),
            (Fintype.sum_prod_type fun q : γ₂ × δ₂ =>
              ∑ ab : α₂ × β₂, P₂ (ab.1, ab.2, q.1, q.2)).symm.trans hW₂.2⟩,
        xq (P := fun d => ∑ c, ∑ ab : α₁ × β₁, P₁ (ab.1, ab.2, c, d))
          (R := fun d => ∑ c, ∑ ab : α₂ × β₂, P₂ (ab.1, ab.2, c, d))
          ⟨fun d => sum_nonneg fun c _ => hW₁.1 (c, d), sum_comm.trans
            ((Fintype.sum_prod_type fun q : γ₁ × δ₁ =>
              ∑ ab : α₁ × β₁, P₁ (ab.1, ab.2, q.1, q.2)).symm.trans hW₁.2)⟩
          ⟨fun d => sum_nonneg fun c _ => hW₂.1 (c, d), sum_comm.trans
            ((Fintype.sum_prod_type fun q : γ₂ × δ₂ =>
              ∑ ab : α₂ × β₂, P₂ (ab.1, ab.2, q.1, q.2)).symm.trans hW₂.2)⟩]
      ring

private lemma kv {α β : Type} [Fintype α] [Fintype β] (Q : α × β → ℝ)
    (n : ℕ) {x₁ y₁ z₁ x₂ y₂ z₂ : ℝ} (h₁ : (x₁, y₁, z₁) ∈ ingletonRegion Q)
    (h₂ : (x₂, y₂, z₂) ∈ ingletonRegion (iidPairPMF Q n)) :
    (x₁ + x₂, y₁ + y₂, z₁ + z₂) ∈ ingletonRegion (iidPairPMF Q (n + 1)) := by
  have heq : iidPairPMF Q (n + 1) = fun ab => Q (ab.1 0, ab.2 0) *
      iidPairPMF Q n (Fin.tail ab.1, Fin.tail ab.2) := funext fun _ => Fin.prod_univ_succ _
  have hmem := zfz h₁ h₂
  rw [← wx (Fin.consEquiv (fun _ : Fin (n + 1) => α)).symm
    (Fin.consEquiv (fun _ : Fin (n + 1) => β)).symm
    (fun ab : (α × (Fin n → α)) × (β × (Fin n → β)) =>
      Q (ab.1.1, ab.2.1) * iidPairPMF Q n (ab.1.2, ab.2.2))] at hmem
  simpa only [heq, Fin.consEquiv_symm_apply] using hmem

private lemma zdu {m n : ℕ} {Q : Fin m × Fin n → ℝ} (hQ : IsJointPMF Q) :
    (0, mutualInfo Q, 0) ∈ ingletonRegion Q ∧ (mutualInfo Q, 0, 0) ∈ ingletonRegion Q ∧
    (0, 0, shannonEntropy (firstMarginal Q)) ∈ ingletonRegion Q := by
  have h1 : (0, mutualInfo Q, 0) ∈ ingletonRegion Q := by
    let P : Fin m × Fin n × (Fin m × Fin n) × Unit → ℝ := fun ω =>
      if ω.2.2.1 = (ω.1, ω.2.1) then Q (ω.1,
      ω.2.1) else 0
    have hP : IsJointPMF P := ⟨fun _ => by dsimp [P]; split_ifs <;> [exact hQ.1 _; exact le_rfl],
      by rw [← zo]; simp [P, ← Fintype.sum_prod_type, hQ.2]⟩
    refine ⟨_, _, inferInstance, inferInstance, P, hP, fun ab => by simp [P, Fintype.sum_prod_type],
      ?_⟩
    unfold ingletonTriple; refine Prod.ext ?_ (Prod.ext ?_ ?_)
    · change condMutualInfo (fun q : Fin m × Fin n × (Fin m × Fin n) =>
        ∑ d : Unit, P (q.1, q.2.1, q.2.2, d)) = 0
      unfold condMutualInfo shannonEntropy
      have s1 : ∀ (a : Fin m) (c : Fin m × Fin n), (∑ b, if c = (a, b) then Q (a, b) else 0) =
          if c.1 = a then Q c else 0 := fun a ⟨c₁, c₂⟩ => by
        simp_rw [Prod.mk.injEq, ite_and]; by_cases h : c₁ = a <;> simp [h]
      have s2 : ∀ (b : Fin n) (c : Fin m × Fin n), (∑ a, if c = (a, b) then Q (a, b) else 0) =
          if c.2 = b then Q c else 0 := fun b ⟨c₁, c₂⟩ => by
        by_cases h : c₂ = b
        · subst h; simp only [Prod.mk.injEq, and_true, sum_ite_eq, Finset.mem_univ, ↓reduceIte]
        · rw [if_neg h]; exact sum_eq_zero fun a _ => if_neg fun (g : (c₁, c₂) = (a, b)) =>
            h (congrArg Prod.snd g)
      have e1 : ∀ (c₁ : Fin m) (c₂ : Fin n),
          (∑ a : Fin m, entropyTerm (if c₁ = a then Q (c₁, c₂) else 0)) =
          entropyTerm (Q (c₁, c₂)) :=
        fun c₁ c₂ => by rw [sum_eq_single c₁ (fun _ _ h => by simp [h.symm, qt])
          (fun h => (h (Finset.mem_univ _)).elim), if_pos rfl]
      have e2 : ∀ (c₁ : Fin m) (c₂ : Fin n),
          (∑ b : Fin n, entropyTerm (if c₂ = b then Q (c₁, c₂) else 0)) =
          entropyTerm (Q (c₁, c₂)) :=
        fun c₁ c₂ => by rw [sum_eq_single c₂ (fun _ _ h => by simp [h.symm, qt])
          (fun h => (h (Finset.mem_univ _)).elim), if_pos rfl]
      have e3 : ∀ (a : Fin m) (b : Fin n),
          (∑ c : Fin m × Fin n, entropyTerm (if c = (a, b) then Q (a, b) else 0)) =
          entropyTerm (Q (a, b)) := fun a b => by
        rw [sum_eq_single (a, b) (fun _ _ h => by simp [h, qt])
          (fun h => (h (Finset.mem_univ _)).elim), if_pos rfl]
      simp only [P, Fintype.sum_unique, s1, s2, Fintype.sum_prod_type]
      have hA : (∑ a : Fin m, ∑ c₁ : Fin m, ∑ c₂ : Fin n,
          entropyTerm (if c₁ = a then Q (c₁, c₂) else 0)) =
          ∑ c₁ : Fin m, ∑ c₂ : Fin n, entropyTerm (Q (c₁, c₂)) := by
        rw [sum_comm]
        exact sum_congr rfl fun c₁ _ => sum_comm.trans
          (sum_congr rfl fun c₂ _ => e1 c₁ c₂)
      have hB : (∑ b : Fin n, ∑ c₁ : Fin m, ∑ c₂ : Fin n,
          entropyTerm (if c₂ = b then Q (c₁, c₂) else 0)) =
          ∑ c₁ : Fin m, ∑ c₂ : Fin n, entropyTerm (Q (c₁, c₂)) := by
        rw [sum_comm]
        exact sum_congr rfl fun c₁ _ => sum_comm.trans
          (sum_congr rfl fun c₂ _ => e2 c₁ c₂)
      have hC : (∑ a : Fin m, ∑ b : Fin n, ∑ c₁ : Fin m, ∑ c₂ : Fin n,
          entropyTerm (if (c₁, c₂) = (a, b) then Q (a, b) else 0)) =
          ∑ a : Fin m, ∑ b : Fin n, entropyTerm (Q (a, b)) :=
        sum_congr rfl fun a _ => sum_congr rfl fun b _ =>
          (Fintype.sum_prod_type fun c : Fin m × Fin n =>
            entropyTerm (if c = (a, b) then Q (a, b) else 0)).symm.trans (e3 a b)
      have hD : (∑ c₁ : Fin m, ∑ c₂ : Fin n,
          entropyTerm (∑ a : Fin m, if c₁ = a then Q (c₁, c₂) else 0)) =
          ∑ c₁ : Fin m, ∑ c₂ : Fin n, entropyTerm (Q (c₁, c₂)) :=
        sum_congr rfl fun c₁ _ => sum_congr rfl fun c₂ _ => by
          simp only [sum_ite_eq, Finset.mem_univ, ↓reduceIte]
      rw [hA, hB, hC, hD]; ring
    · change condMutualInfo (fun q : Fin m × Fin n × Unit =>
        ∑ c : Fin m × Fin n, P (q.1, q.2.1, c, q.2.2)) =
        mutualInfo Q
      unfold condMutualInfo mutualInfo shannonEntropy
      have h1s : (∑ a, ∑ b, Q (a, b)) = 1 := (Fintype.sum_prod_type Q).symm.trans hQ.2
      simp only [P, Fintype.sum_unique, sum_ite_eq', Finset.mem_univ, ↓reduceIte,
        Fintype.sum_prod_type, h1s, xa, sub_zero]
    · change mutualInfo (fun cd : (Fin m × Fin n) × Unit =>
        ∑ ab : Fin m × Fin n, P (ab.1, ab.2, cd.1, cd.2)) = 0
      unfold mutualInfo shannonEntropy
      simp only [P, Fintype.sum_unique, sum_ite_eq, Finset.mem_univ, ↓reduceIte,
        Fintype.sum_prod_type, hQ.2, xa]; ring
  refine ⟨h1, wv h1, ?_⟩
  let P : Fin m × Fin n × Fin m × Fin m → ℝ := fun ω =>
    if ω.2.2.1 = ω.1 ∧ ω.2.2.2 = ω.1 then Q (ω.1, ω.2.1) else 0
  have hP : IsJointPMF P := ⟨fun _ => by dsimp [P]; split_ifs <;> [exact hQ.1 _; exact le_rfl],
    by rw [← zo]; simp [P, ite_and, ← Fintype.sum_prod_type, hQ.2]⟩
  have h0 : condMutualInfo (fun q : Fin m × Fin n × Fin m =>
      if q.2.2 = q.1 then Q (q.1, q.2.1) else 0) = 0 :=
    by
    unfold condMutualInfo shannonEntropy
    have ea : ∀ (c : Fin m), (∑ a : Fin m, entropyTerm (if c = a then ∑ b, Q (a, b) else 0)) =
        entropyTerm (∑ b, Q (c, b)) := fun c => by
      rw [sum_eq_single c (fun _ _ h => by simp [h.symm, qt])
        (fun h => (h (Finset.mem_univ _)).elim), if_pos rfl]
    have eab : ∀ (a : Fin m) (b : Fin n),
        (∑ c : Fin m, entropyTerm (if c = a then Q (a, b) else 0)) = entropyTerm (Q (a, b)) :=
      fun a b => by rw [sum_eq_single a (fun _ _ h => by simp [h, qt])
        (fun h => (h (Finset.mem_univ _)).elim), if_pos rfl]
    have sm : ∀ (a c : Fin m), (∑ b : Fin n, if c = a then Q (a, b) else 0) =
        if c = a then ∑ b, Q (a, b) else 0 := fun a c => by split_ifs <;> simp
    have sb : ∀ (b : Fin n) (c : Fin m), (∑ a : Fin m, if c = a then Q (a, b) else 0) =
        Q (c, b) := fun _ _ => by simp
    have sc : ∀ (c : Fin m), (∑ a : Fin m, if c = a then ∑ b, Q (a, b) else 0) =
        ∑ b, Q (c, b) := fun _ => by simp
    simp only [Fintype.sum_prod_type, sm, sb, sc, eab]
    rw [show (∑ a : Fin m, ∑ c : Fin m, entropyTerm (if c = a then ∑ b, Q (a, b) else 0)) =
      ∑ c : Fin m, entropyTerm (∑ b, Q (c, b)) from
      sum_comm.trans (sum_congr rfl fun c _ => ea c)]
    rw [sum_comm (f := fun (b : Fin n) (c : Fin m) => entropyTerm (Q (c, b)))]; ring
  refine ⟨_, _, inferInstance, inferInstance, P, hP,
    fun ab => by simp [P, Fintype.sum_prod_type, ite_and], ?_⟩
  unfold ingletonTriple
  have sc1 : (fun q : Fin m × Fin n × Fin m => ∑ d, P (q.1, q.2.1, q.2.2, d)) =
      fun q => if q.2.2 = q.1 then Q (q.1, q.2.1) else 0 :=
    funext fun ⟨a, b, c⟩ => by dsimp only [P]; by_cases h : c = a <;> simp [h]
  have sc2 : (fun q : Fin m × Fin n × Fin m => ∑ c, P (q.1, q.2.1, c, q.2.2)) =
      fun q => if q.2.2 = q.1 then Q (q.1, q.2.1) else 0 :=
    funext fun ⟨a, b, d⟩ => by dsimp only [P]; by_cases h : d = a <;> simp [h]
  refine Prod.ext (sc1.symm ▸ h0) (Prod.ext (sc2.symm ▸ h0) ?_)
  unfold mutualInfo shannonEntropy firstMarginal
  have sw : ∀ c d,
      (∑ ab : Fin m × Fin n, P (ab.1, ab.2, c, d)) = if c = d then ∑ b, Q (c, b) else 0 :=
    fun c d => by
      rw [Fintype.sum_prod_type]; dsimp [P]
      by_cases h : c = d
      · subst h; simp only [and_self]
        rw [sum_eq_single c (fun _ _ g => by simp [g.symm]) (fun g => (g (Finset.mem_univ
          _)).elim)]; simp
      · rw [if_neg h]; exact sum_eq_zero fun a _ => sum_eq_zero fun _ _ =>
          if_neg fun (g : c = a ∧ d = a) => h (g.1.trans g.2.symm)
  have ed : ∀ c, (∑ d, entropyTerm (if c = d then ∑ b, Q (c, b) else 0)) =
      entropyTerm (∑ b, Q (c, b)) := fun c => by
    rw [sum_eq_single c (fun _ _ g => by simp [g.symm, qt])
      (fun g => (g (Finset.mem_univ _)).elim), if_pos rfl]
  simp_rw [sw, sum_ite_eq, sum_ite_eq', Finset.mem_univ, if_true, Fintype.sum_prod_type, ed]; ring

private lemma zdv {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ} (hQ : IsJointPMF Q) :
    (0, mutualInfo Q, 0) ∈ ingletonRegion Q ∧ (mutualInfo Q, 0, 0) ∈ ingletonRegion Q ∧
    (0, 0, shannonEntropy (firstMarginal Q)) ∈ ingletonRegion Q := by
  let ea := (Fintype.equivFin α).symm; let eb := (Fintype.equivFin β).symm
  let Q' : Fin (Fintype.card α) × Fin (Fintype.card β) → ℝ := fun p => Q (ea p.1, eb p.2)
  have hQ' : IsJointPMF Q' := ⟨fun _ => hQ.1 _,
    (Fintype.sum_equiv (ea.prodCongr eb) Q' Q fun _ => rfl).trans hQ.2⟩
  have hmi : mutualInfo Q' = mutualInfo Q := by
    unfold mutualInfo
    rw [show (fun i => ∑ j, Q' (i, j)) = fun i => ∑ b, Q (ea i, b) from
          funext fun i => qfe eb (fun b => Q (ea i, b)),
      show (fun j => ∑ i, Q' (i, j)) = fun j => ∑ a, Q (a, eb j) from
      funext fun j => qfe ea (fun a => Q (a, eb j)),
      zt ea (fun a => ∑ b, Q (a, b)), zt eb (fun b => ∑ a, Q (a, b)),
      show shannonEntropy Q' = shannonEntropy Q from zt (ea.prodCongr eb) Q]
  have hf : shannonEntropy (firstMarginal Q') = shannonEntropy (firstMarginal Q) := by
    rw [show firstMarginal Q' = fun i => firstMarginal Q (ea i) from
      funext fun i => Fintype.sum_equiv eb (fun j => Q (ea i, eb j)) (fun b => Q (ea i, b))
        fun _ => rfl]
    exact zt ea (firstMarginal Q)
  simpa only [← wx ea eb Q, hmi, hf] using zdu hQ'

private lemma zds {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ}
    (hQ : IsJointPMF Q) (hdet : IsMutuallyDeterministic Q) {n m₁ m₂ : ℕ} (hm : m₁ + m₂ ≤ n) :
    ((m₁ : ℝ) * shannonEntropy (firstMarginal Q), (m₂ : ℝ) * shannonEntropy (firstMarginal Q),
     ((n - (m₁ + m₂) : ℕ) : ℝ) * shannonEntropy (firstMarginal Q)) ∈
      ingletonRegion (iidPairPMF Q n) := by
  let eα := (Fintype.equivFin α).symm; let eβ := (Fintype.equivFin β).symm
  let Q' : Fin (Fintype.card α) × Fin (Fintype.card β) → ℝ := fun p => Q (eα p.1, eβ p.2)
  have hQ' : IsJointPMF Q' := ⟨fun _ => hQ.1 _,
    (Fintype.sum_equiv (eα.prodCongr eβ) Q' Q fun _ => rfl).trans hQ.2⟩
  have hH : shannonEntropy (firstMarginal Q') = shannonEntropy (firstMarginal Q) :=
    (show firstMarginal Q' = fun i => firstMarginal Q (eα i) from
      funext fun _ => Fintype.sum_equiv eβ _ _ fun _ => rfl) ▸ zt eα _
  have hmi : mutualInfo Q' = shannonEntropy (firstMarginal Q) :=
    (vp hQ'.1 ⟨fun _ _ _ a b => eβ.injective (hdet.1 _ _ _ a b),
      fun _ _ _ a b => eα.injective (hdet.2 _ _ _ a b)⟩).trans hH
  rcases zdv hQ' with ⟨cY, cX, cZ⟩; rw [hmi] at cX cY; rw [hH] at cZ
  have hind : ∀ k a b : ℕ, a + b ≤ k →
      ((a : ℝ) * shannonEntropy (firstMarginal Q), (b : ℝ) * shannonEntropy (firstMarginal Q),
       ((k - (a + b) : ℕ) : ℝ) * shannonEntropy (firstMarginal Q)) ∈
        ingletonRegion (iidPairPMF Q' k) := fun k => by
    induction k with
    | zero =>
      intro a b h
      rw [show a = 0 by omega, show b = 0 by omega]; norm_num
      have h0 := wy (wd hQ' 0)
      rwa [show mutualInfo (iidPairPMF Q' 0) = 0 by
        unfold mutualInfo shannonEntropy iidPairPMF; simp [xa]] at h0
    | succ k ih =>
      intro a b h; rcases a with _ | a
      · rcases b with _ | b
        · convert kv Q' k cZ (ih 0 0 (by omega)) using 1
          rw [Nat.sub_zero, Nat.sub_zero]
          exact Prod.ext (by simp) (Prod.ext (by simp) (by dsimp only; rw [Nat.cast_succ]; ring))
        · convert kv Q' k cY (ih 0 b (by omega)) using 1
          rw [show k + 1 - (0 + (b + 1)) = k - (0 + b) by omega]
          exact Prod.ext (by simp) (Prod.ext (by dsimp only; rw [Nat.cast_succ]; ring) (by simp))
      · convert kv Q' k cX (ih a b (by omega)) using 1
        rw [show k + 1 - (a + 1 + b) = k - (a + b) by omega]
        exact Prod.ext (by dsimp only; rw [Nat.cast_succ]; ring) (Prod.ext (by simp) (by simp))
  exact (wx (Equiv.piCongrRight fun _ => eα) (Equiv.piCongrRight fun _ => eβ)
    (iidPairPMF Q n)) ▸ hind n m₁ m₂ hm

private lemma zcv {α β : Type} [Fintype α] [Fintype β]
    {Q : α × β → ℝ} (hQ : IsJointPMF Q) (hdet : IsMutuallyDeterministic Q) :
    stabilizedIngletonRegion Q = {t : ℝ × ℝ × ℝ | t.1 ∈ Icc 0 (shannonEntropy (firstMarginal Q)) ∧
        t.2.1 ∈ Icc 0 (shannonEntropy (firstMarginal Q)) ∧
        max 0 (shannonEntropy (firstMarginal Q) - t.1 - t.2.1) ≤ t.2.2} := by
  let H := shannonEntropy (firstMarginal Q)
  have hHn : ∀ n, shannonEntropy (firstMarginal (iidPairPMF Q n)) = (n : ℝ) * H := fun n => by
    rw [show firstMarginal (iidPairPMF Q n) = fun a => ∏ i, firstMarginal Q (a i) from
      funext (zht Q n)]
    exact zhg (zer hQ) n
  have hcl : IsClosed {t : ℝ × ℝ × ℝ | t.1 ∈ Icc 0 H ∧ t.2.1 ∈ Icc 0 H ∧
      max 0 (H - t.1 - t.2.1) ≤ t.2.2} :=
    (isClosed_Icc.preimage continuous_fst).inter
      ((isClosed_Icc.preimage (continuous_fst.comp continuous_snd)).inter
        (isClosed_le (continuous_const.max
          ((continuous_const.sub continuous_fst).sub (continuous_fst.comp continuous_snd)))
          (continuous_snd.comp continuous_snd)))
  refine Subset.antisymm (closure_minimal ?_ hcl) ?_
  · intro w hw
    rcases mem_iUnion.mp hw with ⟨n, hw⟩; rcases mem_iUnion.mp hw with ⟨hn, u, hu, rfl⟩
    have hnp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    rcases zed (wd hQ n)
      (zes hQ.1 hdet n) hu with ⟨h1, h2, h3⟩
    rw [hHn n] at h1 h2 h3
    have hi : ∀ v ∈ Icc 0 ((n : ℝ) * H), (n : ℝ)⁻¹ * v ∈ Icc 0 H := fun v hv =>
      ⟨mul_nonneg (inv_nonneg.mpr hnp.le) hv.1,
        (mul_le_mul_of_nonneg_left hv.2 (inv_nonneg.mpr hnp.le)).trans_eq
          (inv_mul_cancel_left₀ hnp.ne' H)⟩
    refine ⟨hi u.1 h1, hi u.2.1 h2, max_le (mul_nonneg (inv_nonneg.mpr hnp.le)
      ((le_max_left _ _).trans h3)) ?_⟩
    have := mul_le_mul_of_nonneg_left ((le_max_right _ _).trans h3) (inv_nonneg.mpr hnp.le)
    rwa [mul_sub, mul_sub, inv_mul_cancel_left₀ hnp.ne'] at this
  · rintro ⟨x, y, z⟩ ⟨hx, hy, hz⟩; dsimp only at hx hy hz
    rcases eq_or_lt_of_le (zfa (zer hQ)) with hH0 | hHp
    · obtain rfl : x = 0 := le_antisymm (hx.2.trans_eq hH0.symm) hx.1
      obtain rfl : y = 0 := le_antisymm (hy.2.trans_eq hH0.symm) hy.1
      have hc := wy hQ
      rw [vp hQ.1 hdet, ← hH0] at hc
      exact vo Q (wg hc ((le_max_left _ _).trans
        hz))
    · change (x, y, z) ∈ closure _; rw [Metric.mem_closure_iff]; intro ε hε
      obtain ⟨N, hN⟩ := exists_nat_gt (2 * H / ε); let n : ℕ := N + 1
      have hn1 : 1 ≤ n := Nat.succ_le_succ N.zero_le; have hnp : (0 : ℝ) < n := Nat.cast_pos.mpr hn1
      have hstep : H / (n : ℝ) < ε / 2 := by
        rw [div_lt_div_iff₀ hnp two_pos]; have : (N : ℝ) < n := by exact_mod_cast N.lt_succ_self
        nlinarith [(div_lt_iff₀ hε).mp hN]
      have hfl : ∀ {u : ℝ}, 0 ≤ u → 0 ≤ u - (n : ℝ)⁻¹ * ((Nat.floor ((n : ℝ) * u / H) : ℝ) * H) ∧
          u - (n : ℝ)⁻¹ * ((Nat.floor ((n : ℝ) * u / H) : ℝ) * H) < H / (n : ℝ) := fun {u} hu => by
        let m := Nat.floor ((n : ℝ) * u / H)
        have hle := (le_div_iff₀ hHp).mp (Nat.floor_le (div_nonneg (mul_nonneg hnp.le hu) hHp.le))
        have hgt := (div_lt_iff₀ hHp).mp (Nat.lt_floor_add_one ((n : ℝ) * u / H))
        have he1 := mul_le_mul_of_nonneg_left hle (inv_nonneg.mpr hnp.le)
        have he2 := mul_lt_mul_of_pos_left hgt (inv_pos.mpr hnp)
        rw [inv_mul_cancel_left₀ hnp.ne'] at he1 he2
        rw [add_mul, one_mul, mul_add, ← div_eq_inv_mul H] at he2
        exact ⟨sub_nonneg.mpr he1, by linarith⟩
      let m₁ := Nat.floor ((n : ℝ) * x / H)
      have hm1_le := Nat.floor_le (div_nonneg (mul_nonneg hnp.le hx.1) hHp.le)
      rcases hfl hx.1 with ⟨h1lo, h1hi⟩
      by_cases hsum : x + y ≤ H
      · let m₂ := Nat.floor ((n : ℝ) * y / H)
        have hm2_le := Nat.floor_le (div_nonneg (mul_nonneg hnp.le hy.1) hHp.le)
        rcases hfl hy.1 with ⟨h2lo, h2hi⟩
        have hm12 : m₁ + m₂ ≤ n := Nat.cast_le (α := ℝ).mp (by
          rw [Nat.cast_add]; exact (add_le_add hm1_le hm2_le).trans
            (by rw [← add_div, div_le_iff₀ hHp]; linarith [mul_le_mul_of_nonneg_left hsum hnp.le]))
        let δz := z - (H - x - y)
        have hδz : 0 ≤ (n : ℝ) * δz :=
          mul_nonneg hnp.le (sub_nonneg.mpr ((le_max_right _ _).trans hz))
        have hmem := wg (zds hQ hdet hm12)
          (le_add_of_nonneg_right hδz)
        refine ⟨_, mem_iUnion.mpr ⟨n, mem_iUnion.mpr ⟨hn1, _, hmem, rfl⟩⟩, ?_⟩
        have hzeq : z - (n : ℝ)⁻¹ * (((n - (m₁ + m₂) : ℕ) : ℝ) * H + (n : ℝ) * δz) =
            -((x - (n : ℝ)⁻¹ * ((m₁ : ℝ) * H)) + (y - (n : ℝ)⁻¹ * ((m₂ : ℝ) * H))) := by
          have := hnp.ne'; rw [Nat.cast_sub hm12]; push_cast; dsimp only [δz]; field_simp; ring
        rw [Prod.dist_eq, Prod.dist_eq]; simp only [Real.dist_eq]
        exact max_lt (by rw [abs_of_nonneg h1lo]; linarith)
          (max_lt (by rw [abs_of_nonneg h2lo]; linarith)
            (by rw [hzeq, abs_neg, abs_of_nonneg (add_nonneg h1lo h2lo)]; linarith))
      · have hm1_n : m₁ ≤ n := Nat.cast_le (α := ℝ).mp
          (hm1_le.trans ((div_le_iff₀ hHp).mpr (mul_le_mul_of_nonneg_left hx.2 hnp.le)))
        let m₂ := n - m₁; have hbase := zds hQ hdet (show m₁ + m₂ ≤ n by omega)
        rw [show n - (m₁ + m₂) = 0 by omega, Nat.cast_zero, zero_mul] at hbase
        let y' := max y ((n : ℝ)⁻¹ * ((m₂ : ℝ) * H))
        have hmi_n : mutualInfo (iidPairPMF Q n) = (n : ℝ) * H :=
          (vp (wd hQ n).1
            (zes hQ.1 hdet n)).trans (hHn n)
        have hy'_le : y' ≤ H := max_le hy.2 (by
          have : (m₂ : ℝ) ≤ n := by exact_mod_cast Nat.sub_le n m₁
          exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right this hHp.le)
            (inv_nonneg.mpr hnp.le)).trans_eq (inv_mul_cancel_left₀ hnp.ne' H))
        have hmem := wk (wd hQ n) hbase
          ((le_div_iff₀ hHp).mp hm1_le) (hmi_n ▸ mul_le_mul_of_nonneg_left hx.2 hnp.le)
          ((mul_inv_cancel_left₀ hnp.ne' ((m₂ : ℝ) * H)) ▸
            mul_le_mul_of_nonneg_left (le_max_right y _) hnp.le)
          (hmi_n ▸ mul_le_mul_of_nonneg_left hy'_le hnp.le)
          (mul_nonneg hnp.le ((le_max_left _ _).trans hz))
        refine ⟨_, mem_iUnion.mpr ⟨n, mem_iUnion.mpr ⟨hn1, _, hmem, rfl⟩⟩, ?_⟩
        rw [Prod.dist_eq, Prod.dist_eq]
        simp only [inv_mul_cancel_left₀ hnp.ne', dist_self, Real.dist_eq]
        refine max_lt hε (max_lt ?_ hε)
        rcases le_total ((n : ℝ)⁻¹ * ((m₂ : ℝ) * H)) y with hle | hge
        · simpa [max_eq_left hle] using hε
        · rw [max_eq_right hge, abs_of_nonpos (sub_nonpos.mpr hge), neg_sub,
            show (n : ℝ)⁻¹ * ((m₂ : ℝ) * H) = H - (n : ℝ)⁻¹ * ((m₁ : ℝ) * H) by
              rw [Nat.cast_sub hm1_n, sub_mul, mul_sub, inv_mul_cancel_left₀ hnp.ne']]
          linarith

private lemma sta1 {α β : Type} [Fintype α] [Fintype β]
    {Q : α × β → ℝ} (hQ : IsJointPMF Q) (hdet : IsMutuallyDeterministic Q)
    {x y : ℝ} (hx : x ∈ Icc 0 (shannonEntropy (firstMarginal Q)))
    (hy : y ∈ Icc 0 (shannonEntropy (firstMarginal Q))) :
    stabilizedLowerEnvelope Q x y = max 0 (shannonEntropy (firstMarginal Q) - x - y) := by
  unfold stabilizedLowerEnvelope; rw [zcv hQ hdet]
  set m := max 0 (shannonEntropy (firstMarginal Q) - x - y)
  exact le_antisymm (csInf_le ⟨0, fun z hz => (le_max_left _ _).trans hz.2.2⟩ ⟨hx, hy, le_rfl⟩)
    (le_csInf ⟨m, hx, hy, le_rfl⟩ fun z hz => hz.2.2)

private lemma hal2 :
    shannonEntropy (firstMarginal halfErasurePMF) = log 2 := by
  rcases hal9 with ⟨h0, h1⟩; unfold shannonEntropy
  rw [Fin.sum_univ_two, h0, h1, xu]; ring

/-- Exact stabilized Ingleton region `W*_{1/2}` (Claim 8) and resolution of Conjecture 3 of Csirmaz
and Csirmaz (`arXiv:2612.04559v1`, Section 7, pp. 24-25): `W*_{1/2}` is the polyhedral epigraph of
`z*_{1/2}(x, y) = max 0 (log 2 - x - y)` over `[0, log 2]²`, strictly contains `W_{1/2}` (so
`W_{1/2} ≠ W*_{1/2}`), and is already separated at `n = 2` independent copies by the midpoint
`(log 2 / 2, log 2 / 2, 0) ∈ (1 / 2) W(Q_{1/2}^2) \ W_{1/2}`. -/
theorem stabilized_half_erasure_and_conjecture_three :
    stabilizedIngletonRegion halfErasurePMF =
      {t : ℝ × ℝ × ℝ | t.1 ∈ Icc 0 (Real.log 2) ∧ t.2.1 ∈ Icc 0 (Real.log 2) ∧
        max 0 (Real.log 2 - t.1 - t.2.1) ≤ t.2.2} ∧
    (∀ x ∈ Icc 0 (Real.log 2), ∀ y ∈ Icc 0 (Real.log 2),
      stabilizedLowerEnvelope halfErasurePMF x y = max 0 (Real.log 2 - x - y)) ∧
    ingletonRegion halfErasurePMF ⊂ stabilizedIngletonRegion halfErasurePMF ∧
    ingletonRegion halfErasurePMF ≠ stabilizedIngletonRegion halfErasurePMF ∧
    (Real.log 2 / 2, Real.log 2 / 2, 0) ∈
      scaleTriple (1 / 2) '' ingletonRegion (iidPairPMF halfErasurePMF 2) ∧
    (Real.log 2 / 2, Real.log 2 / 2, 0) ∉ ingletonRegion halfErasurePMF := by
  have hH := hal2
  have hreg : stabilizedIngletonRegion halfErasurePMF =
      {t : ℝ × ℝ × ℝ | t.1 ∈ Icc 0 (log 2) ∧ t.2.1 ∈ Icc 0 (log 2) ∧
        max 0 (log 2 - t.1 - t.2.1) ≤ t.2.2} := by
    simpa only [hH] using
      zcv vq vh
  have henv : ∀ x ∈ Icc 0 (log 2), ∀ y ∈ Icc 0 (log 2),
      stabilizedLowerEnvelope halfErasurePMF x y = max 0 (log 2 - x - y) := fun x hx y hy => by
    simpa only [hH] using sta1 vq
      vh (by rwa [hH]) (by rwa [hH])
  have h2mem : (log 2 / 2, log 2 / 2, 0) ∈
      scaleTriple (1 / 2) '' ingletonRegion (iidPairPMF halfErasurePMF 2) := by
    have hb := zds vq vh
      (show 1 + 1 ≤ 2 by norm_num)
    rw [hH] at hb
    refine ⟨_, hb, ?_⟩
    unfold scaleTriple; exact Prod.ext (by ring) (Prod.ext (by ring) (by norm_num))
  have hlog2 : 0 < log 2 := log_pos (by norm_num)
  have hx_mem : log 2 / 2 ∈ Icc 0 (log 2) := ⟨by linarith, by linarith⟩
  set αs := halfCoordInv (log 2 / 2); have hαs : αs ∈ Icc (1 / 2) 1 := qs hx_mem
  have hαs_lt : αs < 7 / 10 := zgu
  have hpos : 0 < halfEnvelopeFormula αs αs :=
    (wz hαs hαs).mpr (by nlinarith [hαs.1])
  have hnot : (log 2 / 2, log 2 / 2, 0) ∉ ingletonRegion halfErasurePMF := by
    intro hmem; have heq := (conjecture_two_half_erasure_envelope αs αs hαs hαs).1
    rw [zm hx_mem] at heq
    have hle : lowerEnvelope halfErasurePMF (log 2 / 2) (log 2 / 2) ≤ 0 :=
      csInf_le (zdo _ _ _) hmem
    linarith
  have hstar : (log 2 / 2, log 2 / 2, 0) ∈ stabilizedIngletonRegion halfErasurePMF := by
    rw [hreg]; exact ⟨hx_mem, hx_mem, max_le le_rfl (by linarith)⟩
  have hssub : ingletonRegion halfErasurePMF ⊂ stabilizedIngletonRegion halfErasurePMF :=
    ssubset_iff_subset_ne.mpr ⟨vo _, fun he => hnot (he.symm ▸ hstar)⟩
  exact ⟨hreg, henv, hssub, hssub.ne, h2mem, hnot⟩

private lemma kw {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) (N : ℕ) :
    2 * (∑ k ∈ Finset.range N, u ^ (2 * k + 1) / ((2 * k + 1 : ℕ) : ℝ)) ≤ log ((1 + u) / (1 - u)) ∧
    log ((1 + u) / (1 - u)) ≤ 2 * (∑ k ∈ Finset.range N, u ^ (2 * k + 1) / ((2 * k + 1 : ℕ) : ℝ)) +
        2 * u ^ (2 * N + 1) / (((2 * N + 1 : ℕ) : ℝ) * (1 - u ^ 2)) := by
  let F (t : ℝ) := log ((1 + t) / (1 - t)) -
    2 * ∑ k ∈ Finset.range N, t ^ (2 * k + 1) / ((2 * k + 1 : ℕ) : ℝ)
  have h1u2 : 0 < 1 - u ^ 2 := by nlinarith
  have hdP : ∀ k t, HasDerivAt (fun w : ℝ => w ^ (2 * k + 1) / ((2 * k + 1 : ℕ) : ℝ))
      (t ^ (2 * k)) t := fun k t => ((hasDerivAt_pow (2 * k + 1) t).div_const _).congr_deriv
    (by simp only [Nat.add_sub_cancel]; exact mul_div_cancel_left₀ _ (by positivity))
  have hdF : ∀ t ∈ Ioo (-1 : ℝ) 1, HasDerivAt F (2 * t ^ (2 * N) / (1 - t ^ 2)) t := fun t ht => by
    have h12 : 1 - t ^ 2 ≠ 0 := (by nlinarith [ht.1, ht.2] : 0 < 1 - t ^ 2).ne'
    have hp1 : 0 < 1 + t := by linarith [ht.1]
    have hm1 : 0 < 1 - t := by linarith [ht.2]
    have hdL := (((hasDerivAt_log hp1.ne').comp t ((hasDerivAt_const t (1 : ℝ)).add
        (hasDerivAt_id t))).sub ((hasDerivAt_log hm1.ne').comp t
        ((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_id t)))).congr_of_eventuallyEq (by
          filter_upwards [Ioo_mem_nhds ht.1 ht.2] with w hw
          exact log_div (show 1 + w ≠ 0 by linarith [hw.1])
            (show 1 - w ≠ 0 by linarith [hw.2]))
    refine (hdL.sub ((HasDerivAt.fun_sum fun k _ => hdP k t).const_mul 2)).congr_deriv ?_
    have hg := geom_sum_mul_neg (t ^ 2) N; simp_rw [← pow_mul] at hg
    have hfr : (1 + t)⁻¹ * (0 + 1) - (1 - t)⁻¹ * (0 - 1) = 2 / (1 - t ^ 2) := by
      have := hp1.ne'; have := hm1.ne'; field_simp; ring
    rw [hfr, eq_div_iff h12, sub_mul, div_mul_cancel₀ _ h12]; linarith
  rcases eq_or_lt_of_le hu0 with rfl | hup
  · simp [zero_pow (Nat.succ_ne_zero _)]
  have hF0 : F 0 = 0 := by simp [F, zero_pow (Nat.succ_ne_zero _)]
  have hmvt : ∀ {G G' : ℝ → ℝ}, G 0 = 0 → (∀ t ∈ Icc 0 u, HasDerivAt G (G' t) t) →
      (∀ t ∈ Ioo 0 u, 0 ≤ G' t) → 0 ≤ G u := fun {G G'} h0 hd hnn => by
    obtain ⟨ξ, hξ, hsl⟩ := exists_hasDerivAt_eq_slope G G' hup
      (fun t ht => (hd t ht).continuousAt.continuousWithinAt) (fun t ht => hd t ⟨ht.1.le, ht.2.le⟩)
    rw [h0, sub_zero, sub_zero, eq_div_iff hup.ne'] at hsl; linarith [mul_nonneg (hnn ξ hξ) hup.le]
  have hlo := hmvt hF0 (fun t ht => hdF t ⟨by linarith [ht.1], ht.2.trans_lt hu1⟩) fun t ht =>
    div_nonneg (mul_nonneg zero_le_two (pow_nonneg ht.1.le _)) (by nlinarith [ht.1, ht.2.trans hu1])
  have hhi := hmvt (G := fun t => 2 * (t ^ (2 * N + 1) / ((2 * N + 1 : ℕ) : ℝ)) / (1 - u ^ 2) - F t)
    (by simp [hF0, zero_pow (Nat.succ_ne_zero _)])
    (fun t ht => (((hdP N t).const_mul 2).div_const (1 - u ^ 2)).sub
      (hdF t ⟨by linarith [ht.1], ht.2.trans_lt hu1⟩))
    fun t ht => sub_nonneg.mpr (by
      simp only [mul_div_assoc]
      exact mul_le_mul_of_nonneg_left ((div_le_div_iff_of_pos_left (pow_pos ht.1 _)
        (show 0 < 1 - t ^ 2 by nlinarith [ht.1, ht.2, hu1]) h1u2).mpr
        (by nlinarith [ht.1, ht.2])) zero_le_two)
  dsimp only [F] at hlo hhi
  refine ⟨by linarith, ?_⟩
  have he : 2 * (u ^ (2 * N + 1) / ((2 * N + 1 : ℕ) : ℝ)) / (1 - u ^ 2) =
      2 * u ^ (2 * N + 1) / (((2 * N + 1 : ℕ) : ℝ) * (1 - u ^ 2)) := by
    rw [mul_div_assoc, div_div, mul_div_assoc]
  linarith

private lemma ve : 69314707 / 100000000 < log 2 ∧ log 2 < 69314719 / 100000000 := by
  have h := kw (u := 1 / 3) (by norm_num) (by norm_num) 6
  simp only [show ((1 : ℝ) + 1 / 3) / (1 - 1 / 3) = 2 by norm_num, sum_range_succ,
    sum_range_zero] at h; norm_num at h; exact ⟨by linarith [h.1], by linarith [h.2]⟩

private lemma qcl : 109861217 / 100000000 < log 3 ∧ log 3 < 109861230 / 100000000 := by
  have h := kw (u := 1 / 5) (by norm_num) (by norm_num) 5
  have h3 : log 3 = log 2 + log ((1 + (1 / 5 : ℝ)) / (1 - 1 / 5)) := by
    rw [← log_mul (by norm_num) (by norm_num)]; norm_num
  simp only [sum_range_succ, sum_range_zero] at h; norm_num at h
  exact ⟨by linarith [h.1, ve.1], by linarith [h.2, ve.2]⟩

private lemma zbd : 160943769 / 100000000 < log 5 ∧ log 5 < 160943794 / 100000000 := by
  have h := kw (u := 1 / 9) (by norm_num) (by norm_num) 4
  have h5 : log 5 = 2 * log 2 + log ((1 + (1 / 9 : ℝ)) / (1 - 1 / 9)) := by
    rw [show (2 : ℝ) * log 2 = log (2 ^ 2) by rw [log_pow]; norm_num,
      ← log_mul (by norm_num) (by norm_num)]; norm_num
  simp only [sum_range_succ, sum_range_zero] at h; norm_num at h
  exact ⟨by linarith [h.1, ve.1], by linarith [h.2, ve.2]⟩

private def km (a : ℤ) (lo hi : ℝ) : ℝ := if 0 ≤ a then (a : ℝ) * lo else (a : ℝ) * hi
private def kk (a : ℤ) (lo hi : ℝ) : ℝ := if 0 ≤ a then (a : ℝ) * hi else (a : ℝ) * lo

private lemma kb (a : ℤ) {x lo hi : ℝ} (h : lo < x ∧ x < hi) :
    km a lo hi ≤ (a : ℝ) * x ∧ (a : ℝ) * x ≤ kk a lo hi := by
  unfold km kk; split_ifs with ha
  · exact ⟨mul_le_mul_of_nonneg_left h.1.le (Int.cast_nonneg_iff.mpr ha),
      mul_le_mul_of_nonneg_left h.2.le (Int.cast_nonneg_iff.mpr ha)⟩
  · have hn : (a : ℝ) ≤ 0 := Int.cast_nonpos.mpr (le_of_not_ge ha)
    exact ⟨mul_le_mul_of_nonpos_left h.2.le hn, mul_le_mul_of_nonpos_left h.1.le hn⟩

private lemma xd (a₂ a₃ a₅ : ℤ) (u q lo hi : ℝ) (hq : 0 < q := by norm_num)
    (hu : |u| < 1 := by norm_num)
    (hfac : q = (2 : ℝ) ^ a₂ * (3 : ℝ) ^ a₃ * (5 : ℝ) ^ a₅ * ((1 + u) / (1 - u)) := by
      norm_num [zpow_neg])
    (hlo : lo < -q * (kk a₂ (69314707 / 100000000) (69314719 / 100000000) +
      kk a₃ (109861217 / 100000000) (109861230 / 100000000) +
      kk a₅ (160943769 / 100000000) (160943794 / 100000000) +
      if 0 ≤ u then 2 * u + 2 * u ^ 3 / (3 * (1 - u ^ 2)) else 2 * u) := by norm_num [kk])
    (hhi : -q * (km a₂ (69314707 / 100000000) (69314719 / 100000000) +
      km a₃ (109861217 / 100000000) (109861230 / 100000000) +
      km a₅ (160943769 / 100000000) (160943794 / 100000000) +
      if 0 ≤ u then 2 * u else 2 * u + 2 * u ^ 3 / (3 * (1 - u ^ 2))) < hi := by
      norm_num [km]) :
    lo < entropyTerm q ∧ entropyTerm q < hi := by
  rcases abs_lt.mp hu with ⟨hu1, hu2⟩
  have hlog : log q = a₂ * log 2 + a₃ * log 3 + a₅ * log 5 + log ((1 + u) / (1 - u)) := by
    rw [hfac, log_mul (by positivity) (div_pos (by linarith) (by linarith)).ne',
      log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity),
      log_zpow, log_zpow, log_zpow]
  have huv : (if 0 ≤ u then 2 * u else 2 * u + 2 * u ^ 3 / (3 * (1 - u ^ 2))) ≤
      log ((1 + u) / (1 - u)) ∧ log ((1 + u) / (1 - u)) ≤
      if 0 ≤ u then 2 * u + 2 * u ^ 3 / (3 * (1 - u ^ 2)) else 2 * u := by
    split_ifs with h0
    · simpa [sum_range_one] using kw h0 hu2 1
    · have hb := kw (show 0 ≤ -u by linarith) (by linarith) 1
      rw [show log ((1 + -u) / (1 - -u)) = -log ((1 + u) / (1 - u)) by
        rw [← log_inv, inv_div]; congr 1; ring] at hb
      simp only [sum_range_one, mul_zero, zero_add, pow_one, Nat.cast_one, div_one, neg_sq] at hb
      have he : 2 * (-u) ^ 3 / (3 * (1 - u ^ 2)) = -(2 * u ^ 3 / (3 * (1 - u ^ 2))) := by ring
      exact ⟨by linarith [hb.2], by linarith [hb.1]⟩
  unfold entropyTerm
  exact ⟨hlo.trans_le (by nlinarith [(kb a₂ ve).2, (kb a₃ qcl).2,
      (kb a₅ zbd).2, huv.2]),
    hhi.trans_le' (by nlinarith [(kb a₂ ve).1, (kb a₃ qcl).1,
      (kb a₅ zbd).1, huv.1])⟩

private lemma zct {α₁ α₂ β₁ β₂ : ℝ}
    (hα₁ : α₁ ∈ Icc (1 / 2) 1) (hα₂ : α₂ ∈ Icc (1 / 2) 1) (hα : α₁ ≤ α₂)
    (hβ₁ : β₁ ∈ Icc (1 / 2) 1) (hβ₂ : β₂ ∈ Icc (1 / 2) 1) (hβ : β₁ ≤ β₂) :
    halfEnvelopeFormula α₂ β₂ ≤ halfEnvelopeFormula α₁ β₁ := by
  have hr : ∀ {a b₁ b₂}, a ∈ Icc (1 / 2 : ℝ) 1 → b₁ ∈ Icc (1 / 2 : ℝ) 1 →
      b₂ ∈ Icc (1 / 2 : ℝ) 1 → b₁ ≤ b₂ → halfEnvelopeFormula a b₂ ≤ halfEnvelopeFormula a b₁ := by
    intro a b₁ b₂ ha hb₁ hb₂ hle
    by_cases hp : a * b₂ ≤ 1 / 2; swap
    · rw [show halfEnvelopeFormula a b₂ = 0 from if_neg hp]
      exact jg ha hb₁
    rcases eq_or_lt_of_le hle with rfl | hlt; · exact le_rfl
    rcases eq_or_lt_of_le ha.1 with rfl | hap
    · simp only [vv hb₁, vv hb₂]
      linarith [xi hb₁ hb₂ hlt]
    have ha' : a ∈ Ioo (1 / 2) 1 := ⟨hap, lt_of_le_of_ne ha.2 fun h1 => by linarith [h1 ▸ hp,
      hb₁.1]⟩
    exact neg_le_neg_iff.mp (xh (a := b₁) (b := b₂)
      (ContinuousOn.neg fun (w : ℝ) (hw : w ∈ Icc b₁ b₂) =>
        ContinuousWithinAt.comp (f := fun u => (a, u))
          (zdf (a, w) ⟨ha, hb₁.1.trans hw.1, hw.2.trans hb₂.2⟩)
          (continuousWithinAt_const.prodMk continuousWithinAt_id)
          (fun _ (hu : _ ∈ Icc b₁ b₂) => ⟨ha, hb₁.1.trans hu.1, hu.2.trans hb₂.2⟩))
      (fun b hb => (zgl ha' ⟨hb₁.1.trans_lt hb.1, hb.2.trans_le hb₂.2⟩
        ((mul_lt_mul_of_pos_left hb.2 (by linarith)).trans_le hp)).neg)
      (fun b hb => neg_pos.mpr (by
        have hb' : b ∈ Ioo (1 / 2) 1 := ⟨hb₁.1.trans_lt hb.1, hb.2.trans_le hb₂.2⟩
        linarith [mul_pos (va ha' hb'
          ((mul_lt_mul_of_pos_left hb.2 (by linarith)).trans_le hp)).1
          (xe hb'.1)]))
      ⟨le_rfl, hlt.le⟩ ⟨hlt.le, le_rfl⟩ hlt).le
  exact (hr hα₂ hβ₁ hβ₂ hβ).trans (by
    rw [kf α₂, kf α₁]; exact hr hβ₁ hα₁ hα₂ hα)

private lemma zfw :
    halfCoordInv (log 2 / 2) ∈ Ioo (6469 / 10000) (647 / 1000) ∧
    halfEnvelopeSurface (log 2 / 2) (log 2 / 2) ∈ Ioo (63 / 1000) (631 / 10000) := by
  have hl2 := ve
  have heh : 69314707 / 200000000 < entropyTerm (1 / 2) ∧
      entropyTerm (1 / 2) < 69314719 / 200000000 := by
    rw [xu]; exact ⟨by linarith [hl2.1], by linarith [hl2.2]⟩
  have ea1 := xd 0 4 (-3) (-11 / 12949) (6469 / 10000)
    (2817656 / 10000000) (2817665 / 10000000)
  have eb1 := xd (-7) 2 1 (41 / 18791) (3531 / 10000)
    (3675782 / 10000000) (3675787 / 10000000)
  have es1 := xd 1 (-5) 2 (533 / 500533) (1031 / 5000)
    (3255708 / 10000000) (3255712 / 10000000)
  have em1 := xd 2 (-3) 0 (-337 / 79663) (1469 / 10000)
    (2817546 / 10000000) (2817548 / 10000000)
  have hF_lo : halfCoordMap (6469 / 10000) < log 2 / 2 := by
    unfold halfCoordMap; rw [show (6469 : ℝ) / 10000 - 1 / 2 = 1469 / 10000 by norm_num]
    linarith [em1.2, heh.2, ea1.1, hl2.1]
  have hG_lo : halfEnvelopeFormula (6469 / 10000) (6469 / 10000) < 631 / 10000 := by
    unfold halfEnvelopeFormula binaryEntropy
    rw [if_pos (by norm_num), show (1 : ℝ) - 6469 / 10000 = 3531 / 10000 by norm_num,
      show (3 : ℝ) / 2 - 6469 / 10000 - 6469 / 10000 = 1031 / 5000 by norm_num,
      show (6469 : ℝ) / 10000 - 1 / 2 = 1469 / 10000 by norm_num]
    linarith [ea1.2, eb1.2, es1.1, em1.1, heh.1]
  have ea2 := xd 0 4 (-3) (-109 / 129491) (64691 / 100000)
    (2817599 / 10000000) (2817608 / 10000000)
  have eb2 := xd (-7) 2 1 (611 / 281861) (35309 / 100000)
    (3675778 / 10000000) (3675783 / 10000000)
  have es2 := xd 1 (-5) 2 (5087 / 5005087) (10309 / 50000)
    (3255592 / 10000000) (3255596 / 10000000)
  have em2 := xd 2 (-3) 0 (-3343 / 796657) (14691 / 100000)
    (2817637 / 10000000) (2817639 / 10000000)
  have hF_hi : log 2 / 2 < halfCoordMap (64691 / 100000) := by
    unfold halfCoordMap; rw [show (64691 : ℝ) / 100000 - 1 / 2 = 14691 / 100000 by norm_num]
    linarith [em2.1, heh.1, ea2.2, hl2.2]
  have hG_hi : 63 / 1000 < halfEnvelopeFormula (64691 / 100000) (64691 / 100000) := by
    unfold halfEnvelopeFormula binaryEntropy
    rw [if_pos (by norm_num), show (1 : ℝ) - 64691 / 100000 = 35309 / 100000 by norm_num,
      show (3 : ℝ) / 2 - 64691 / 100000 - 64691 / 100000 = 10309 / 50000 by norm_num,
      show (64691 : ℝ) / 100000 - 1 / 2 = 14691 / 100000 by norm_num]
    linarith [ea2.1, eb2.1, es2.2, em2.2, heh.2]
  have hx : log 2 / 2 ∈ Icc 0 (log 2) := ⟨by linarith [hl2.1], by linarith [hl2.1]⟩
  have hc1 : (6469 / 10000 : ℝ) ∈ Icc (1 / 2) 1 := by norm_num
  have hc2 : (64691 / 100000 : ℝ) ∈ Icc (1 / 2) 1 := by norm_num
  have hα_gt : 6469 / 10000 < halfCoordInv (log 2 / 2) := by
    simpa only [xb hc1] using
      xp (xt hc1) hx hF_lo
  have hα_lt : halfCoordInv (log 2 / 2) < 64691 / 100000 := by
    simpa only [xb hc2] using
      xp hx (xt hc2) hF_hi
  have hα_cc : halfCoordInv (log 2 / 2) ∈ Icc (1 / 2) 1 := qs hx
  refine ⟨⟨hα_gt, by linarith⟩, ?_, ?_⟩
  · exact lt_of_lt_of_le hG_hi (zct hα_cc hc2 hα_lt.le hα_cc hc2 hα_lt.le)
  · exact lt_of_le_of_lt (zct hc1 hα_cc hα_gt.le hc1 hα_cc hα_gt.le) hG_lo

private lemma zfe {α β : Type} [Fintype α] [Fintype β]
    {Q : α × β → ℝ} (hQ : IsJointPMF Q) (hdet : IsMutuallyDeterministic Q)
    {π₀ y : ℝ} (_hπ : 0 < π₀) (hπ_le : ∀ a, 0 < firstMarginal Q a → π₀ ≤ firstMarginal Q a)
    (hy : y ∈ Ioo 0 (-π₀ * log (1 - π₀))) :
    (shannonEntropy (firstMarginal Q) - y, y, 0) ∉ ingletonRegion Q := by
  rintro ⟨γ, δ, _, _, P, hP, hM, heq⟩; let pa := firstMarginal Q; let H := shannonEntropy pa
  rcases Prod.mk.inj heq with ⟨hx_eq, hyz⟩; rcases Prod.mk.inj hyz with ⟨hy_eq, hz_eq⟩
  let R : α × γ × δ → ℝ := fun q => ∑ b, P (q.1, b, q.2.1, q.2.2)
  have hR : IsJointPMF R := ⟨fun _ => sum_nonneg fun _ _ => hP.1 _, by
    rw [← zk, show (∑ a, ∑ c, ∑ d, ∑ b, P (a, b, c, d)) =
      ∑ a, ∑ b, ∑ c, ∑ d, P (a, b, c, d) from sum_congr rfl fun _ _ =>
        (sum_congr rfl fun _ _ => sum_comm).trans sum_comm]
    exact (zo P).trans hP.2⟩
  let Rac : α × γ → ℝ := fun ac => ∑ d, R (ac.1, ac.2, d)
  let Rad : α × δ → ℝ := fun ad => ∑ c, R (ad.1, c, ad.2)
  let W : γ × δ → ℝ := fun cd => ∑ a, R (a, cd.1, cd.2); let u : γ → ℝ := fun c => ∑ d, W (c, d)
  let v : δ → ℝ := fun d => ∑ c, W (c, d)
  have hRa : ∀ a, (∑ cd : γ × δ, R (a, cd.1, cd.2)) = pa a := fun a =>
    sum_comm.trans (sum_congr rfl fun b _ => hM (a, b))
  have hpa_d : ∀ a, ∑ d, Rad (a, d) = pa a := fun a => by
    rw [← hRa a, Fintype.sum_prod_type, sum_comm]
  have hW : IsJointPMF W := ⟨fun _ => sum_nonneg fun _ _ => hR.1 _, by
    rw [Fintype.sum_prod_type, show (∑ c, ∑ d, ∑ a, R (a, c, d)) = ∑ a, ∑ c, ∑ d, R (a, c, d) from
      (sum_congr rfl fun _ _ => sum_comm).trans sum_comm]
    exact (zk R).trans hR.2⟩
  have hW_eq : mutualInfo W = 0 := by
    rwa [← show (fun cd : γ × δ => ∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2)) = W from
      funext fun cd => Fintype.sum_prod_type fun ab : α × β => P (ab.1, ab.2, cd.1, cd.2)]
  have hind : ∀ c d, W (c, d) = u c * v d := (xw hW).mp hW_eq
  have hcmi_red : ∀ {Γ Δ : Type} [Fintype Γ] [Fintype Δ] (F : α × β × Γ × Δ → ℝ),
      (∀ ω, 0 ≤ F ω) → (∀ ab, (∑ g, ∑ e, F (ab.1, ab.2, g, e)) = Q ab) →
      condMutualInfo (fun abg : α × β × Γ => ∑ e, F (abg.1, abg.2.1, abg.2.2, e)) =
        shannonEntropy (fun ag : α × Γ => ∑ e, ∑ b, F (ag.1, b, ag.2, e)) -
          shannonEntropy (fun g => ∑ ae : α × Δ, ∑ b, F (ae.1, b, g, ae.2)) := by
    intro Γ Δ _ _ F hF hFM
    rw [kz (fun _ => sum_nonneg fun _ _ => hF _)
      (by rwa [show (fun ab => ∑ g, ∑ e, F (ab.1, ab.2, g, e)) = Q from funext hFM])]
    exact congrArg₂ Sub.sub (congrArg shannonEntropy (funext fun _ => sum_comm))
      (congrArg shannonEntropy (funext fun _ => by
        simp_rw [Fintype.sum_prod_type]; exact sum_congr rfl fun _ _ => sum_comm))
  have hxc := (hcmi_red P hP.1 fun ab => (Fintype.sum_prod_type _).symm.trans (hM ab)).symm.trans
    hx_eq
  have hyd := (hcmi_red (fun q => P (q.1, q.2.1, q.2.2.2, q.2.2.1)) (fun _ => hP.1 _) fun ab =>
    sum_comm.trans ((Fintype.sum_prod_type _).symm.trans (hM ab))).symm.trans hy_eq
  have hid := zet R
  rw [show (fun a => ∑ cd : γ × δ, R (a, cd.1, cd.2)) = pa from funext hRa, hxc, hyd, hW_eq,
    show H - y + y + 0 - H = 0 by ring] at hid
  let cyc : γ × δ × α ≃ α × γ × δ :=
    ⟨fun q => (q.2.2, q.1, q.2.1), fun p => (p.2.1, p.2.2, p.1), fun _ => rfl, fun _ => rfl⟩
  let Rf : γ × δ × α → ℝ := fun q => R (q.2.2, q.1, q.2.1)
  have hT' : IsJointPMF Rf :=
    ⟨fun _ => hR.1 _, (Fintype.sum_equiv cyc Rf R fun _ => rfl).trans hR.2⟩
  have hsm : shannonEntropy W ≤ shannonEntropy R := zee hR
  have hcmi0 : condMutualInfo Rf = 0 :=
    le_antisymm (by dsimp only [Rf, W] at hid hsm ⊢; linarith) (wf hT')
  have hdet_a : ∀ c d a₁ a₂, 0 < R (a₁, c, d) → 0 < R (a₂, c, d) → a₁ = a₂ := by
    intro c d a₁ a₂ h1 h2
    have hsum : (∑ cd : γ × δ, entropyTerm (W cd)) = ∑ cd : γ × δ, ∑ a, entropyTerm (R (a, cd.1,
      cd.2)) := by
      have : shannonEntropy R = shannonEntropy W := by linarith
      unfold shannonEntropy at this; rw [← this, Fintype.sum_prod_type, sum_comm]
    exact zgn (fun a => hR.1 (a, c, d))
      ((sum_eq_sum_iff_of_le fun q _ => zbj (fun a => hR.1 (a, q.1, q.2))
        ((single_le_sum (fun r _ => hW.1 r) (Finset.mem_univ q)).trans_eq hW.2)).mp hsum
        (c, d) (Finset.mem_univ _)) h1 h2
  have hrect : ∀ a c d, 0 < Rac (a, c) → 0 < Rad (a, d) → 0 < R (a, c, d) := by
    intro a c d hac had
    have hpa : 0 < pa a := lt_of_lt_of_le had
      ((single_le_sum (fun d' _ => sum_nonneg fun c' _ => hR.1 (a, c', d'))
        (Finset.mem_univ d)).trans_eq (hpa_d a))
    rw [zdt hT'.1] at hcmi0
    have h0a := (sum_eq_zero_iff_of_nonneg fun a' _ => by
      change 0 ≤ (∑ cd : γ × δ, R (a', cd.1, cd.2)) * _; rw [hRa a']
      rcases eq_or_lt_of_le (sum_nonneg fun b _ => hQ.1 (a', b)) with h0 | hp
      · rw [show pa a' = 0 from h0.symm, zero_mul]
      · have hp' : 0 < pa a' := hp
        exact mul_nonneg hp'.le (vl ⟨fun q => div_nonneg (hR.1 (a', q.1, q.2))
            hp'.le, by
          simp_rw [Rf, div_eq_mul_inv, ← sum_mul, hRa a', mul_inv_cancel₀ hp'.ne']⟩)).mp
      hcmi0 a (Finset.mem_univ a)
    have h0a' : pa a * mutualInfo (fun cd : γ × δ => R (a, cd.1, cd.2) / pa a) = 0 := by
      dsimp only [Rf] at h0a; rwa [hRa a] at h0a
    have hprod := (xw ⟨fun cd => div_nonneg (hR.1 (a, cd.1, cd.2)) hpa.le, by
        simp_rw [div_eq_mul_inv, ← sum_mul, hRa a, mul_inv_cancel₀ hpa.ne']⟩).mp
      ((mul_eq_zero.mp h0a').resolve_left hpa.ne') c d
    simp_rw [div_eq_mul_inv, ← sum_mul] at hprod
    exact pos_of_mul_pos_left (hprod.symm ▸ (by positivity :
      0 < Rac (a, c) * (pa a)⁻¹ * (Rad (a, d) * (pa a)⁻¹))) (inv_nonneg.mpr hpa.le)
  let Cset : α → Finset γ := fun a => Finset.univ.filter fun c => 0 < Rac (a, c)
  let U : α → ℝ := fun a => ∑ c ∈ Cset a, u c
  have hu_nn : ∀ c, 0 ≤ u c := fun c => sum_nonneg fun d _ => hW.1 (c, d)
  have hu_sum : ∑ c, u c = 1 := (Fintype.sum_prod_type W).symm.trans hW.2
  have hU_le1 : ∀ a, U a ≤ 1 := fun a =>
    (sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun c _ _ => hu_nn c).trans_eq hu_sum
  have hRad_eq : ∀ a d, 0 < Rad (a, d) → Rad (a, d) = U a * v d := fun a d had => by
    change (∑ c, R (a, c, d)) = (∑ c ∈ Cset a, u c) * v d
    rw [sum_mul, ← sum_subset (Finset.subset_univ (Cset a)) fun c _ hnc =>
      le_antisymm ((single_le_sum (fun d' _ => hR.1 (a, c, d')) (Finset.mem_univ d)).trans
        (le_of_not_gt fun hp => hnc (mem_filter.mpr ⟨Finset.mem_univ c, hp⟩)))
        (hR.1 (a, c, d))]
    refine sum_congr rfl fun c hc => ?_
    have hpos := hrect a c d (mem_filter.mp hc).2 had; rw [← hind c d]; symm
    refine sum_eq_single a (fun a' _ hne => ?_) fun h => absurd (Finset.mem_univ _) h
    by_contra hnz; exact hne (hdet_a c d a' a (lt_of_le_of_ne (hR.1 _) (Ne.symm hnz)) hpos)
  have hU_ge : ∀ a, pa a ≤ U a := fun a => by
    rw [← hpa_d a]
    refine (sum_le_sum (g := fun d => U a * v d) fun d _ => ?_).trans_eq ?_
    · rcases eq_or_lt_of_le (sum_nonneg fun c _ => hR.1 (a, c, d)) with h0 | hp
      · rw [show Rad (a, d) = 0 from h0.symm]
        exact mul_nonneg (sum_nonneg fun c _ => hu_nn c) (sum_nonneg fun c _ => hW.1 (c, d))
      · exact (hRad_eq a d hp).le
    · dsimp only [U]; rw [← mul_sum, show (∑ d, v d) = 1 from
        sum_comm.trans ((Fintype.sum_prod_type W).symm.trans hW.2), mul_one]
  have hy_f : y = ∑ a, -(pa a * log (U a)) := by
    have hv_rad : ∀ d, ∑ a, Rad (a, d) = v d := fun _ => sum_comm
    rw [← hyd, show (fun d => ∑ ac : α × γ, R (ac.1, ac.2, d)) = v from funext fun _ =>
      (Fintype.sum_prod_type _).trans sum_comm]
    unfold shannonEntropy; rw [Fintype.sum_prod_type, sum_comm, ← sum_sub_distrib]
    have hpd : ∀ d, (∑ a, entropyTerm (Rad (a, d))) - entropyTerm (v d) =
        ∑ a, -(Rad (a, d) * log (U a)) := fun d => by
      rcases eq_or_lt_of_le (sum_nonneg fun c _ => hW.1 (c, d)) with h0 | hvp
      · have hv0 : v d = 0 := h0.symm
        have ha0 : ∀ a, Rad (a, d) = 0 := fun a => (sum_eq_zero_iff_of_nonneg fun a' _ =>
            sum_nonneg fun c _ => hR.1 (a', c, d)).mp ((hv_rad d).trans hv0) a
            (Finset.mem_univ a)
        simp [ha0, hv0, qt]
      · have hpt : ∀ a, entropyTerm (Rad (a, d)) =
            -(Rad (a, d) * log (U a)) + -(Rad (a, d) * log (v d)) := fun a => by
          rcases eq_or_lt_of_le (sum_nonneg fun c _ => hR.1 (a, c, d)) with ha0 | hap
          · rw [show Rad (a, d) = 0 from ha0.symm]; simp [qt]
          · have he := hRad_eq a d hap
            unfold entropyTerm; rw [(congrArg log he).trans
              (log_mul (pos_of_mul_pos_left (he ▸ hap) hvp.le).ne' hvp.ne')]; ring
        rw [show (∑ a, entropyTerm (Rad (a, d))) = _ from sum_congr rfl fun a _ => hpt a,
          sum_add_distrib]; simp_rw [← neg_mul]
        rw [← sum_mul, sum_neg_distrib, hv_rad d]; unfold entropyTerm; ring
    rw [show (∑ d, ((∑ a, entropyTerm (Rad (a, d))) - entropyTerm (v d))) = _ from
      sum_congr rfl fun d _ => hpd d, sum_comm]
    exact sum_congr rfl fun a _ => by rw [sum_neg_distrib, ← sum_mul, hpa_d]
  have htnn : ∀ a, 0 ≤ -(pa a * log (U a)) := fun a => by
    rcases eq_or_lt_of_le (sum_nonneg fun b _ => hQ.1 (a, b)) with h0 | hp
    · rw [show pa a = 0 from h0.symm, zero_mul, neg_zero]
    · exact neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos hp.le
        (log_nonpos (hp.trans_le (hU_ge a)).le (hU_le1 a)))
  obtain ⟨k, hpk, hUk⟩ : ∃ k, 0 < pa k ∧ U k < 1 := by
    by_contra hall; refine hy.1.ne' (hy_f.trans (sum_eq_zero fun a _ => ?_))
    rcases eq_or_lt_of_le (sum_nonneg fun b _ => hQ.1 (a, b)) with h0 | hp
    · rw [show pa a = 0 from h0.symm, zero_mul, neg_zero]
    · rw [le_antisymm (hU_le1 a) (le_of_not_gt fun h => hall ⟨a, hp, h⟩), log_one, mul_zero,
        neg_zero]
  obtain ⟨d₀, hd₀⟩ : ∃ d₀, 0 < Rad (k, d₀) := by_contra fun h => (hpa_d k ▸ hpk).ne'
    (sum_eq_zero fun d _ => le_antisymm (le_of_not_gt fun hp => h ⟨d, hp⟩)
      (sum_nonneg fun c _ => hR.1 (k, c, d)))
  obtain ⟨c₀, hnc₀, huc₀⟩ : ∃ c₀, c₀ ∉ Cset k ∧ 0 < u c₀ := by
    by_contra hall; refine hUk.not_ge ?_
    have he : U k = ∑ c, u c := sum_subset (Finset.subset_univ (Cset k))
      fun c _ hc => le_antisymm (le_of_not_gt fun hp => hall ⟨c, hc, hp⟩) (hu_nn c)
    linarith
  have hvd₀ : 0 < v d₀ :=
    pos_of_mul_pos_right (hRad_eq k d₀ hd₀ ▸ hd₀) (sum_nonneg fun c _ => hu_nn c)
  obtain ⟨l, hRl⟩ : ∃ l, 0 < R (l, c₀, d₀) := by
    by_contra! h
    linarith [sum_nonpos fun a (_ : a ∈ Finset.univ) => h a,
      (hind c₀ d₀).symm ▸ mul_pos huc₀ hvd₀]
  have hc₀_l : c₀ ∈ Cset l := mem_filter.mpr ⟨Finset.mem_univ _,
    hRl.trans_le (single_le_sum (fun d _ => hR.1 (l, c₀, d)) (Finset.mem_univ d₀))⟩
  have hd₀_l : 0 < Rad (l, d₀) :=
    hRl.trans_le (single_le_sum (fun c _ => hR.1 (l, c, d₀)) (Finset.mem_univ c₀))
  have hpl : 0 < pa l := hRl.trans_le
    ((single_le_sum (fun q _ => hR.1 (l, q.1, q.2)) (Finset.mem_univ (c₀, d₀))).trans_eq (hRa l))
  have hlk : l ≠ k := fun he => hnc₀ (he ▸ hc₀_l)
  have hUsum : U k + U l ≤ 1 := by
    simp only [U, Cset, sum_filter]; rw [← sum_add_distrib, ← hu_sum]
    refine sum_le_sum fun c _ => ?_
    by_cases hk : 0 < Rac (k, c) <;> by_cases hl : 0 < Rac (l, c)
    · exact (hlk (hdet_a c d₀ l k (hrect l c d₀ hl hd₀_l) (hrect k c d₀ hk hd₀))).elim
    · simp [hk, hl]
    · simp [hk, hl]
    · simp [hk, hl, hu_nn c]
  have hUk_pos : 0 < U k := hpk.trans_le (hU_ge k)
  have hUk_le : U k ≤ 1 - π₀ := by linarith [(hπ_le l hpl).trans (hU_ge l)]
  have hlg : -log (1 - π₀) ≤ -log (U k) := neg_le_neg (log_le_log hUk_pos hUk_le)
  have hterm := mul_le_mul (hπ_le k hpk) hlg
    (neg_nonneg.mpr (log_nonpos (hUk_pos.trans_le hUk_le).le (by linarith))) hpk.le
  have hy_ge := (single_le_sum (fun a _ => htnn a) (Finset.mem_univ k)).trans_eq hy_f.symm
  linarith [hy.2]

/-- Unique global maximum and certified rational enclosure of the stabilization gap
`z_{1/2}(x, y) - z*_{1/2}(x, y)` on `[0, log 2]²`: the gap is nonnegative everywhere, attains its
strict global maximum uniquely at `(log 2 / 2, log 2 / 2)`, with parameter
`α_* = F⁻¹(log 2 / 2) ∈ (6469 / 10000, 647 / 1000)` and maximum gap
`z_{1/2}(log 2 / 2, log 2 / 2) ∈ (63 / 1000, 631 / 10000)`. -/
theorem half_erasure_stabilization_gap_unique_max :
    (∀ x ∈ Icc 0 (Real.log 2), ∀ y ∈ Icc 0 (Real.log 2),
      0 ≤ lowerEnvelope halfErasurePMF x y - stabilizedLowerEnvelope halfErasurePMF x y ∧
      ((x, y) ≠ (Real.log 2 / 2, Real.log 2 / 2) →
        lowerEnvelope halfErasurePMF x y - stabilizedLowerEnvelope halfErasurePMF x y <
          lowerEnvelope halfErasurePMF (Real.log 2 / 2) (Real.log 2 / 2) -
            stabilizedLowerEnvelope halfErasurePMF (Real.log 2 / 2) (Real.log 2 / 2))) ∧
    halfCoordInv (Real.log 2 / 2) ∈ Ioo (6469 / 10000) (647 / 1000) ∧
    lowerEnvelope halfErasurePMF (Real.log 2 / 2) (Real.log 2 / 2) ∈
      Ioo (63 / 1000) (631 / 10000) := by
  have hl2 : 0 < log 2 := log_pos (by norm_num)
  have hmid : log 2 / 2 ∈ Icc 0 (log 2) := ⟨by linarith, by linarith⟩
  have hsurf : ∀ x ∈ Icc 0 (log 2), ∀ y ∈ Icc 0 (log 2),
      lowerEnvelope halfErasurePMF x y = halfEnvelopeSurface x y := fun x hx y hy => by
    have h := (conjecture_two_half_erasure_envelope _ _ (qs hy) (qs
      hx)).1
    rwa [zm hy, zm hx] at h
  have hstar := stabilized_half_erasure_and_conjecture_three.2.1
  rcases zfw with ⟨hα_iv, hG_iv⟩
  let gap (x y : ℝ) := halfEnvelopeSurface x y - max 0 (log 2 - x - y)
  have hgnn : ∀ x ∈ Icc 0 (log 2), ∀ y ∈ Icc 0 (log 2), 0 ≤ gap x y := fun x hx y hy => by
    have hm := (conjecture_two_half_erasure_envelope _ _ (qs hy) (qs
      hx)).2.1
    rw [zm hy, zm hx] at hm
    exact sub_nonneg.mpr (stabilized_half_erasure_and_conjecture_three.1 ▸
      vo halfErasurePMF hm).2.2
  have hgmp : 0 < gap (log 2 / 2) (log 2 / 2) := by
    simp only [gap, sub_half, sub_self, max_self, sub_zero]; linarith [hG_iv.1]
  have hdω : ∀ u ∈ Ioo 0 (log 2 / 2),
      halfCoordInv (log 2 - u) * halfCoordInv u < 1 / 2 := fun u hu => by
    have hu' : u ∈ Icc 0 (log 2) := ⟨hu.1.le, by linarith [hu.2]⟩
    have hv' : log 2 - u ∈ Icc 0 (log 2) := ⟨by linarith [hu.2], by linarith [hu.1]⟩
    have hno := hal2 ▸ zfe
      vq vh (π₀ := 1 / 2) (by norm_num)
      (fun a _ => by rcases hal9 with ⟨h0, h1⟩; fin_cases a <;> simp [h0,
        h1])
      ⟨hu.1, by rw [show (1 : ℝ) - 1 / 2 = 2⁻¹ by norm_num, log_inv]; linarith [hu.2]⟩
    have hm := (conjecture_two_half_erasure_envelope _ _ (qs hu') (qs
      hv')).2.1
    rw [zm hu', zm hv', kf] at hm
    exact (wz (qs hv') (qs hu')).mp
      (lt_of_le_of_ne (jg (qs hv') (qs hu'))
        fun h0 => hno (h0 ▸ hm))
  have hdiag : ∀ x ∈ Icc 0 (log 2), gap x (log 2 - x) ≤ gap (log 2 / 2) (log 2 / 2) ∧
      (x ≠ log 2 / 2 → gap x (log 2 - x) < gap (log 2 / 2) (log 2 / 2)) := by
    have hhf : ∀ u ∈ Icc 0 (log 2 / 2), u < log 2 / 2 →
        gap u (log 2 - u) < gap (log 2 / 2) (log 2 / 2) := fun u hu hlt => by
      rcases eq_or_lt_of_le hu.1 with rfl | hup
      · rw [show gap 0 (log 2 - 0) = 0 by
          simp only [gap, halfEnvelopeSurface, vn, vi, sub_zero, sub_self, max_self,
            zcm (show (1 : ℝ) ∈ Icc (1 / 2) 1 by norm_num), xx]]; exact hgmp
      · have hbox : ∀ z ∈ Icc u (log 2 / 2),
            (z, log 2 - z) ∈ Icc 0 (log 2) ×ˢ Icc 0 (log 2) := fun z hz =>
          ⟨⟨hup.le.trans hz.1, by linarith [hz.2]⟩, ⟨by linarith [hz.2], by linarith [hz.1]⟩⟩
        have hm := xh (a := u) (b := log 2 / 2)
          (fun w hw => ContinuousWithinAt.comp (f := fun z => (z, log 2 - z))
            (ke (w, log 2 - w) (hbox w hw))
            (continuousWithinAt_id.prodMk (continuousWithinAt_const.sub continuousWithinAt_id))
            hbox)
          (fun w hw => wt ⟨hup.trans hw.1, by linarith [hw.2]⟩
            ⟨by linarith [hw.2], by linarith [hw.1]⟩ (hdω w ⟨hup.trans hw.1, hw.2⟩) rfl rfl
            (hasDerivAt_id w) ((hasDerivAt_id w).const_sub _))
          (fun w hw => by
            have h1 : w ∈ Ioo 0 (log 2) := ⟨hup.trans hw.1, by linarith [hw.2]⟩
            have h2 : log 2 - w ∈ Ioo 0 (log 2) := ⟨by linarith [hw.2], by linarith [hw.1]⟩
            linarith [zgh (qx h1).1
              (xp ⟨h1.1.le, h1.2.le⟩ ⟨h2.1.le, h2.2.le⟩ (by linarith [hw.2]))
              (qx h2).2 (hdω w ⟨h1.1, hw.2⟩)])
          ⟨le_rfl, hlt.le⟩ ⟨hlt.le, le_rfl⟩ hlt
        have hm' : halfEnvelopeSurface u (log 2 - u) <
            halfEnvelopeSurface (log 2 / 2) (log 2 - log 2 / 2) := hm
        rw [show log 2 - log 2 / 2 = log 2 / 2 by ring] at hm'
        have eg : ∀ z, gap z (log 2 - z) = halfEnvelopeSurface z (log 2 - z) := fun z => by
          simp only [gap, show log 2 - z - (log 2 - z) = 0 by ring, max_self, sub_zero]
        rw [eg u]; have e2 := eg (log 2 / 2)
        rw [show log 2 - log 2 / 2 = log 2 / 2 by ring] at e2; rwa [e2]
    refine fun x hx => by
      have hs : x ≠ log 2 / 2 → gap x (log 2 - x) < gap (log 2 / 2) (log 2 / 2) :=
        fun hne => (lt_or_gt_of_ne hne).elim (fun h => hhf x ⟨hx.1, h.le⟩ h) fun h => by
          have := hhf (log 2 - x) ⟨by linarith [hx.2], by linarith⟩ (by linarith)
          rwa [sub_sub_cancel, show gap (log 2 - x) x = gap x (log 2 - x) by
            dsimp [gap]; rw [vu]; congr 2; ring] at this
      exact ⟨if h : x = log 2 / 2 then by subst h; rw [sub_half] else (hs h).le, hs⟩
  refine ⟨fun x hx y hy => ?_, hα_iv, by rwa [hsurf _ hmid _ hmid]⟩
  rw [hsurf x hx y hy, hstar x hx y hy, hsurf _ hmid _ hmid, hstar _ hmid _ hmid]
  refine ⟨hgnn x hx y hy, fun hne => ?_⟩
  change gap x y < gap (log 2 / 2) (log 2 / 2); rcases eq_or_lt_of_le hx.1 with rfl | hxp
  · rw [show gap 0 y = 0 by
      simp only [gap, halfEnvelopeSurface, vn, sub_zero, zcm (qs hy), zm hy,
        max_eq_right (sub_nonneg.mpr hy.2), sub_self]]; exact hgmp
  rcases eq_or_lt_of_le hy.1 with rfl | hyp
  · rw [show gap x 0 = 0 by
      simp only [gap, halfEnvelopeSurface, vn, sub_zero, vv (qs hx), zm hx,
        max_eq_right (sub_nonneg.mpr hx.2), sub_self]]; exact hgmp
  by_cases hω : halfCoordInv y * halfCoordInv x < 1 / 2; swap
  · have h0 : halfEnvelopeSurface x y = 0 := by
      unfold halfEnvelopeSurface
      rcases eq_or_lt_of_le (le_of_not_gt hω) with heq | hgt
      · unfold halfEnvelopeFormula; rw [if_pos heq.symm.le]
        exact zco (qs hy) (qs hx) heq.symm
      · exact if_neg (not_le.mpr hgt)
    have hnn := hgnn x hx y hy; simp only [gap, h0] at hnn ⊢
    rwa [le_antisymm (by linarith) (le_max_left 0 _), sub_self]
  have hx1 : x < log 2 := lt_of_le_of_ne hx.2 fun h => by
    rw [h, vi, mul_one] at hω; linarith [(qs hy).1]
  have hy1 : y < log 2 := lt_of_le_of_ne hy.2 fun h => by
    rw [h, vi, one_mul] at hω; linarith [(qs hx).1]
  let x₁ := log 2 - y; have hx₁c : x₁ ∈ Icc 0 (log 2) := ⟨by linarith, by linarith⟩
  have hdle : gap x₁ y ≤ gap (log 2 / 2) (log 2 / 2) := by simpa [x₁] using (hdiag x₁ hx₁c).1
  have hsc : ∀ {a b}, 0 ≤ a → b ≤ log 2 → ContinuousOn (halfEnvelopeSurface · y) (Icc a b) :=
    fun ha hb u hu => ContinuousWithinAt.comp (f := fun v => (v, y))
      (ke (u, y) ⟨⟨ha.trans hu.1, hu.2.trans hb⟩, hy⟩)
      (continuousWithinAt_id.prodMk continuousWithinAt_const)
      fun _ hv => ⟨⟨ha.trans hv.1, hv.2.trans hb⟩, hy⟩
  rcases lt_trichotomy (x + y) (log 2) with hlt | heq | hgt
  · have hsub : ∀ u ∈ Ioo x x₁, halfCoordInv y * halfCoordInv u < 1 / 2 := fun u hu => by
      have huc : u ∈ Icc 0 (log 2) := ⟨(hxp.trans hu.1).le, hu.2.le.trans hx₁c.2⟩
      have hge := hgnn u huc y hy
      have hmx : max 0 (log 2 - u - y) = log 2 - u - y :=
        max_eq_right (by have : u < log 2 - y := hu.2; linarith)
      dsimp only [gap] at hge; rw [hmx] at hge
      exact (wz (qs hy) (qs huc)).mp
        (by have : u < log 2 - y := hu.2; unfold halfEnvelopeSurface at hge; linarith)
    have hm := xh (f := fun u => halfEnvelopeSurface u y - (log 2 - u - y))
      (f' := fun u => -qy (halfCoordInv y) (halfCoordInv u) - (-1)) (a := x) (b := x₁)
      ((hsc hxp.le hx₁c.2).sub ((continuousOn_const.sub continuousOn_id).sub continuousOn_const))
      (fun u hu => (jh ⟨hxp.trans hu.1, hu.2.trans_le hx₁c.2⟩ ⟨hyp, hy1⟩
        (hsub u hu)).sub (((hasDerivAt_id u).const_sub (log 2)).sub_const y))
      (fun u hu => by linarith [(va (qx ⟨hyp, hy1⟩)
        (qx ⟨hxp.trans hu.1, hu.2.trans_le hx₁c.2⟩) (hsub u hu)).2])
      ⟨le_rfl, by dsimp [x₁]; linarith⟩ ⟨by dsimp [x₁]; linarith, le_rfl⟩ (by dsimp [x₁]; linarith)
    simp only [gap, max_eq_right (show 0 ≤ log 2 - x - y by linarith),
      show log 2 - x₁ - y = 0 by dsimp [x₁]; ring, max_self] at hdle ⊢; linarith
  · rw [show y = log 2 - x by linarith]
    exact (hdiag x hx).2 fun hm => hne (Prod.ext hm (by linarith))
  · have hsub : ∀ u ∈ Ioo x₁ x, halfCoordInv y * halfCoordInv u < 1 / 2 := fun u hu =>
      (mul_lt_mul_of_pos_left (xp ⟨hx₁c.1.trans hu.1.le, hu.2.le.trans hx.2⟩
        hx hu.2) (by linarith [(qs hy).1])).trans hω
    have hm := xh (a := x₁) (b := x) (hsc hx₁c.1 hx.2).neg
      (fun u hu => (jh ⟨hx₁c.1.trans_lt hu.1, hu.2.trans hx1⟩ ⟨hyp, hy1⟩
        (hsub u hu)).neg)
      (fun u hu => by linarith [(va (qx ⟨hyp, hy1⟩)
        (qx ⟨hx₁c.1.trans_lt hu.1, hu.2.trans hx1⟩) (hsub u hu)).1])
      ⟨le_rfl, by dsimp [x₁]; linarith⟩ ⟨by dsimp [x₁]; linarith, le_rfl⟩ (by dsimp [x₁]; linarith)
    have hlt' : halfEnvelopeSurface x y < halfEnvelopeSurface x₁ y := neg_lt_neg_iff.mp hm
    simp only [gap, max_eq_left (show log 2 - x - y ≤ 0 by linarith),
      show log 2 - x₁ - y = 0 by dsimp [x₁]; ring, max_self, sub_zero] at hdle ⊢; linarith

/-- Universal stabilization dichotomy for mutually deterministic finite pairs (answering Section
9(a) of Csirmaz and Csirmaz, `arXiv:2612.04559v1`, p. 30): for every finite mutually deterministic
joint distribution `Q` with `H = H(a)`, `W*(Q)` is the epigraph of `max 0 (H - x - y)` over
`[0, H]²`, `W(Q) = W*(Q)` holds if and only if `H = 0`, and whenever `H > 0`, the minimum positive
marginal atom `π_min` satisfies `0 < π_min ≤ 1 / 2` and every `y ∈ (0, -π_min log (1 - π_min))`
yields `(H - y, y, 0) ∈ W*(Q) \ W(Q)`. -/
theorem mutually_deterministic_stabilization_dichotomy {α β : Type} [Fintype α] [Fintype β]
    {Q : α × β → ℝ} (hQ : IsJointPMF Q) (hdet : IsMutuallyDeterministic Q) :
    stabilizedIngletonRegion Q =
      {t : ℝ × ℝ × ℝ | t.1 ∈ Icc 0 (shannonEntropy (firstMarginal Q)) ∧
        t.2.1 ∈ Icc 0 (shannonEntropy (firstMarginal Q)) ∧
        max 0 (shannonEntropy (firstMarginal Q) - t.1 - t.2.1) ≤ t.2.2} ∧
    (ingletonRegion Q = stabilizedIngletonRegion Q ↔
      shannonEntropy (firstMarginal Q) = 0) ∧
    (0 < shannonEntropy (firstMarginal Q) →
      minPosAtom (firstMarginal Q) ∈ Ioc 0 (1 / 2) ∧
      ∀ y ∈ Ioo 0 (-minPosAtom (firstMarginal Q) *
          Real.log (1 - minPosAtom (firstMarginal Q))),
        (shannonEntropy (firstMarginal Q) - y, y, 0) ∈
          stabilizedIngletonRegion Q \ ingletonRegion Q) := by
  have hreg := zcv hQ hdet; let pa := firstMarginal Q
  have hpa := zer hQ; let H := shannonEntropy pa
  have hpos : 0 < H → minPosAtom pa ∈ Ioc 0 (1 / 2) ∧
      ∀ y ∈ Ioo 0 (-minPosAtom pa * log (1 - minPosAtom pa)),
        (H - y, y, 0) ∈ stabilizedIngletonRegion Q \ ingletonRegion Q := fun hHp => by
    obtain ⟨w, hw⟩ : ∃ w, 0 < pa w := by_contra fun h =>
      (by linarith [hpa.2] : (0 : ℝ) ≠ ∑ a, pa a)
        (sum_eq_zero fun a _ => le_antisymm (le_of_not_gt fun hp => h ⟨a, hp⟩) (hpa.1 a)).symm
    obtain ⟨a₀, ha₀m, ha₀_min⟩ := (Finset.univ.filter fun a => 0 < pa a).exists_min_image pa
      ⟨w, mem_filter.mpr ⟨Finset.mem_univ w, hw⟩⟩
    have ha₀ : 0 < pa a₀ := (mem_filter.mp ha₀m).2
    have hle : ∀ a, 0 < pa a → pa a₀ ≤ pa a := fun a ha =>
      ha₀_min a (mem_filter.mpr ⟨Finset.mem_univ a, ha⟩)
    have hmeq : minPosAtom pa = pa a₀ := le_antisymm
      (csInf_le ⟨0, fun _ ⟨_, ha, hr⟩ => hr ▸ ha.le⟩ ⟨a₀, ha₀, rfl⟩)
      (le_csInf ⟨pa a₀, a₀, ha₀, rfl⟩ fun _ ⟨a, ha, hr⟩ => hr ▸ hle a ha)
    have ha₀1 : pa a₀ < 1 := lt_of_le_of_ne
      ((single_le_sum (fun a _ => hpa.1 a) (Finset.mem_univ a₀)).trans_eq hpa.2) fun h1 =>
        hHp.ne' ((sum_eq_single a₀ (fun a _ hne => by
          have hza : pa a = 0 := by_contra fun hz => by
            have := (qca hpa.1 hne.symm).trans_eq hpa.2
            have := lt_of_le_of_ne (hpa.1 a) (Ne.symm hz); linarith
          rw [hza, qt])
          fun h => absurd (Finset.mem_univ _) h).trans (by rw [h1, xa]))
    obtain ⟨a₁, hne₁, ha₁⟩ : ∃ a₁, a₁ ≠ a₀ ∧ 0 < pa a₁ := by_contra fun hall => ha₀1.ne
      ((sum_eq_single a₀ (fun a _ hne =>
        le_antisymm (le_of_not_gt fun hp => hall ⟨a, hne, hp⟩) (hpa.1 a))
        fun h => absurd (Finset.mem_univ _) h).symm.trans hpa.2)
    have hhalf : pa a₀ ≤ 1 / 2 := by
      linarith [hle a₁ ha₁, (qca hpa.1 hne₁.symm).trans_eq hpa.2]
    let eα := Fintype.equivFin α
    let g (k : Fin (Fintype.card α)) := if k = eα a₀ then 0 else pa (eα.symm k)
    have hgs : (∑ k, g k) = 1 - pa a₀ := by
      have hs := (Fintype.sum_equiv eα.symm (pa ∘ eα.symm) pa fun _ => rfl).trans hpa.2
      rw [← add_sum_erase _ _ (Finset.mem_univ (eα a₀))] at hs
      have he : (∑ k ∈ Finset.univ.erase (eα a₀), pa (eα.symm k)) = ∑ k, g k := by
        rw [← add_sum_erase _ g (Finset.mem_univ (eα a₀))]; simp only [g, ↓reduceIte, zero_add]
        exact sum_congr rfl fun k hk => (if_neg (ne_of_mem_erase hk)).symm
      dsimp only [Function.comp_def] at hs; simp only [Equiv.symm_apply_apply] at hs; linarith
    have het := hgs ▸ zbj (f := g)
      (fun k => by dsimp [g]; split_ifs <;> [exact le_rfl; exact hpa.1 _]) (by linarith)
    have hsp : H = entropyTerm (pa a₀) + ∑ k, entropyTerm (g k) := by
      rw [show H = ∑ k, entropyTerm (pa (eα.symm k)) from (zt eα.symm pa).symm,
        ← add_sum_erase _ _ (Finset.mem_univ (eα a₀)),
        ← add_sum_erase _ (fun k => entropyTerm (g k)) (Finset.mem_univ (eα a₀))]
      simp only [Equiv.symm_apply_apply, g, ↓reduceIte, qt, zero_add]
      exact congrArg (entropyTerm (pa a₀) + ·) (sum_congr rfl fun k hk => by
        rw [if_neg (ne_of_mem_erase hk)])
    have hbd : -pa a₀ * log (1 - pa a₀) ≤ H := by
      have : -pa a₀ * log (1 - pa a₀) ≤ entropyTerm (pa a₀) := by
        unfold entropyTerm; nlinarith [log_le_log ha₀ (show pa a₀ ≤ 1 - pa a₀ by linarith)]
      linarith [kc (show 0 ≤ 1 - pa a₀ by linarith) (by linarith)]
    exact hmeq.symm ▸ ⟨⟨ha₀, hhalf⟩, fun y hy => ⟨hreg.symm ▸ ⟨⟨by linarith [hy.2],
      by linarith [hy.1]⟩,
      ⟨hy.1.le, by linarith [hy.2]⟩, max_le le_rfl (by linarith)⟩,
      zfe hQ hdet ha₀ hle hy⟩⟩
  refine ⟨hreg, ⟨fun heq => by_contra fun hne => ?_, fun hH0 => ?_⟩, hpos⟩
  · rcases hpos (lt_of_le_of_ne (zfa hpa) (Ne.symm hne)) with ⟨hπ, hsep⟩
    have hb : 0 < -minPosAtom pa * log (1 - minPosAtom pa) := by
      nlinarith [hπ.1, log_neg (show 0 < 1 - minPosAtom pa by linarith [hπ.2]) (by linarith [hπ.1])]
    rcases hsep _ ⟨half_pos hb, half_lt_self hb⟩ with ⟨hs, hn⟩; exact hn (heq.symm ▸ hs)
  · refine Subset.antisymm (vo Q) ?_
    rw [hreg, hH0]; rintro ⟨x, y, z⟩ ⟨hx, hy, hz⟩
    rw [show x = 0 from le_antisymm hx.2 hx.1, show y = 0 from le_antisymm hy.2 hy.1]
    have hc := wy hQ
    rw [(vp hQ.1 hdet).trans hH0] at hc
    exact wg hc ((le_max_left _ _).trans hz)

/-- Low-parameter symmetric binary erasure region (Claim 6 of Csirmaz and Csirmaz,
`arXiv:2612.04559v1`, Section 7, p. 22): for every `p ∈ (0, 1 / 4]`, `symErasurePMF p` has mutual
information `symErasureInfo p`, its Ingleton region contains the origin `(0, 0, 0)`, both `z_p` and
`z*_p` vanish identically on `[0, r_p]²`, and `W_p` already coincides with `W*_p` over `[0, r_p]²`.
-/
theorem sym_erasure_low_p_envelope {p : ℝ} (hp : p ∈ Ioc 0 (1 / 4)) :
    IsJointPMF (symErasurePMF p) ∧
    mutualInfo (symErasurePMF p) = symErasureInfo p ∧
    (0, 0, 0) ∈ ingletonRegion (symErasurePMF p) ∧
    (∀ x ∈ Icc 0 (symErasureInfo p), ∀ y ∈ Icc 0 (symErasureInfo p),
      lowerEnvelope (symErasurePMF p) x y = 0 ∧
      stabilizedLowerEnvelope (symErasurePMF p) x y = 0) ∧
    ingletonRegion (symErasurePMF p) ∩
        {t | t.1 ≤ symErasureInfo p ∧ t.2.1 ≤ symErasureInfo p} =
      stabilizedIngletonRegion (symErasurePMF p) ∩
        {t | t.1 ≤ symErasureInfo p ∧ t.2.1 ≤ symErasureInfo p} ∧
    ingletonRegion (symErasurePMF p) ∩
        {t | t.1 ≤ symErasureInfo p ∧ t.2.1 ≤ symErasureInfo p} =
      {t | t.1 ∈ Icc 0 (symErasureInfo p) ∧ t.2.1 ∈ Icc 0 (symErasureInfo p) ∧ 0 ≤ t.2.2} := by
  have hQ := zfd hp.1.le (by linarith [hp.2])
  have hmi := zhd hp.1.le; let q : ℝ := (1 - sqrt (1 - 4 * p)) / 2
  have hq0 : 0 ≤ q := div_nonneg (sub_nonneg.mpr
    (sqrt_le_one.mpr (by linarith [hp.1]))) zero_le_two
  have hq1 : 0 ≤ 1 - q := by dsimp [q]; linarith [sqrt_nonneg (1 - 4 * p)]
  have hqp : q * (1 - q) = p := by dsimp [q]; nlinarith [sq_sqrt (show 0 ≤ 1 - 4 *
    p by linarith [hp.2])]
  let B (i : Fin 2) : ℝ := if i = 0 then 1 - q else q
  let fA (c d : Fin 2) : Fin 2 := if c = 0 ∧ d = 1 then 0 else 1
  let P (ω : Fin 2 × Fin 2 × Fin 2 × Fin 2) : ℝ :=
    if ω.1 = fA ω.2.2.1 ω.2.2.2 ∧ ω.2.1 = fA ω.2.2.2 ω.2.2.1 then B ω.2.2.1 * B ω.2.2.2 else 0
  have hB : IsJointPMF B := ⟨fun i => by fin_cases i <;> simp [B, hq0, hq1],
    by simp [B, Fin.sum_univ_two]⟩
  have hW : ∀ c d, (∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, d)) = B c * B d := fun c d => by
    rw [Fintype.sum_prod_type, sum_eq_single (fA c d)
        (fun _ _ g => sum_eq_zero fun _ _ => if_neg fun q => g q.1)
        (fun g => (g (Finset.mem_univ _)).elim),
      sum_eq_single (fA d c) (fun _ _ g => if_neg fun q => g q.2)
        (fun g => (g (Finset.mem_univ _)).elim), if_pos ⟨rfl, rfl⟩]
  have hP : IsJointPMF P := ⟨fun _ =>
    by dsimp only [P]; split_ifs <;> [exact mul_nonneg (hB.1 _) (hB.1 _); exact le_rfl], by
    rw [← zo, show (∑ a, ∑ b, ∑ c, ∑ d, P (a, b, c, d)) =
        ∑ c, ∑ d, ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, c, d) by
      simp only [Fintype.sum_prod_type, Fin.sum_univ_two]; ring]
    simp_rw [hW, ← mul_sum, ← sum_mul, hB.2, one_mul]⟩
  have hM : HasBaseMarginal (symErasurePMF p) P := by
    rcases wi p with ⟨v00, v10, v01, v11⟩
    rintro ⟨a, b⟩; fin_cases a <;> fin_cases b <;>
      simp only [Fin.zero_eta, Fin.mk_one, Fin.isValue, Fintype.sum_prod_type, Fin.sum_univ_two,
        P, fA, B, Fin.zero_ne_one, one_ne_zero, and_self, and_false, false_and, ↓reduceIte] <;>
      nlinarith [v00, v01, v10, v11, hqp]
  have hcmi0 : ∀ T : Fin 2 × Fin 2 × Fin 2 → ℝ,
      (∀ a b c, T (a, b, c) = ∑ d, if a = fA c d ∧ b = fA d c then B c * B d else 0) →
      condMutualInfo T = 0 := fun T hT => by
    unfold condMutualInfo shannonEntropy
    simp only [hT, Fintype.sum_prod_type, Fin.sum_univ_two, Fin.isValue, fA, B,
      Fin.zero_ne_one, one_ne_zero, and_self, and_false, false_and, ↓reduceIte,
      add_zero, zero_add, qt,
      show q * (1 - q) + q * q = q by ring]; ring
  have h000 : (0, 0, 0) ∈ ingletonRegion (symErasurePMF p) :=
    ⟨Fin 2, Fin 2, inferInstance, inferInstance, P, hP, hM, by
      unfold ingletonTriple; exact Prod.ext
        (hcmi0 (fun q => ∑ d, P (q.1, q.2.1, q.2.2, d)) fun _ _ _ => rfl)
        (Prod.ext
          (by
            have hsw : condMutualInfo (fun q : Fin 2 × Fin 2 × Fin 2 =>
                ∑ c, P (q.1, q.2.1, c, q.2.2)) =
                condMutualInfo (fun q : Fin 2 × Fin 2 × Fin 2 =>
                  ∑ c, P (q.2.1, q.1, c, q.2.2)) := by
              have es1 : shannonEntropy (fun q : Fin 2 × Fin 2 × Fin 2 =>
                    ∑ c, P (q.2.1, q.1, c, q.2.2)) =
                  shannonEntropy (fun q : Fin 2 × Fin 2 × Fin 2 =>
                    ∑ c, P (q.1, q.2.1, c, q.2.2)) := by
                unfold shannonEntropy; simp only [Fintype.sum_prod_type]; exact sum_comm
              have es2 : (fun d : Fin 2 => ∑ ab : Fin 2 × Fin 2, ∑ c, P (ab.2, ab.1, c, d)) =
                  fun d => ∑ ab : Fin 2 × Fin 2, ∑ c, P (ab.1, ab.2, c, d) :=
                funext fun _ => by simp only [Fintype.sum_prod_type]; exact sum_comm
              unfold condMutualInfo; rw [es1, es2]; ring
            exact hsw.trans (hcmi0 _ fun a b d => sum_congr rfl fun c _ => by
              dsimp only [P]; rw [mul_comm (B c) (B d)]
              exact if_congr (and_comm (a := b = fA c d)) rfl rfl))
          (by
            have hWf : (fun cd : Fin 2 × Fin 2 =>
                ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, cd.1, cd.2)) =
                fun cd => B cd.1 * B cd.2 := funext fun cd => hW cd.1 cd.2
            dsimp only; rw [hWf]
            exact (xw ⟨fun cd => mul_nonneg (hB.1 cd.1) (hB.1 cd.2), by
              simp_rw [Fintype.sum_prod_type, ← mul_sum, ← sum_mul, hB.2, one_mul]⟩).mpr
              fun _ _ => by simp_rw [← mul_sum, ← sum_mul, hB.2, mul_one, one_mul]))⟩
  have hfill : ∀ x ∈ Icc 0 (symErasureInfo p), ∀ y ∈ Icc 0 (symErasureInfo p), ∀ z ≥ 0,
      (x, y, z) ∈ ingletonRegion (symErasurePMF p) := fun _ hx _ hy _ hz =>
    wk hQ h000 hx.1 (hmi ▸ hx.2) hy.1 (hmi ▸ hy.2) hz
  have hsnn : ∀ t ∈ stabilizedIngletonRegion (symErasurePMF p), 0 ≤ t.1 ∧ 0 ≤ t.2.1 ∧ 0 ≤ t.2.2 :=
    closure_minimal (fun _ hw => by
      rcases mem_iUnion.mp hw with ⟨_, hw⟩; rcases mem_iUnion.mp hw with ⟨_, _, hu, rfl⟩
      rcases xs hu with ⟨a, b, c⟩; exact ⟨by positivity, by positivity,
        by positivity⟩)
      ((isClosed_le continuous_const continuous_fst).inter
        ((isClosed_le continuous_const (continuous_fst.comp continuous_snd)).inter
          (isClosed_le continuous_const (continuous_snd.comp continuous_snd))))
  have hez : ∀ {S : Set (ℝ × ℝ × ℝ)} {x y}, (x, y, 0) ∈ S → (∀ t ∈ S, 0 ≤ t.2.2) →
      sInf {z | (x, y, z) ∈ S} = 0 := fun h0 hn =>
    le_antisymm (csInf_le ⟨0, fun _ h => hn _ h⟩ h0) (le_csInf ⟨0, h0⟩ fun _ h => hn _ h)
  have heq1 : ingletonRegion (symErasurePMF p) ∩
      {t | t.1 ≤ symErasureInfo p ∧ t.2.1 ≤ symErasureInfo p} =
      {t | t.1 ∈ Icc 0 (symErasureInfo p) ∧ t.2.1 ∈ Icc 0 (symErasureInfo p) ∧ 0 ≤ t.2.2} :=
    Subset.antisymm (fun _ ⟨ht, hx, hy⟩ => ⟨⟨(xs ht).1, hx⟩,
      ⟨(xs ht).2.1, hy⟩, (xs ht).2.2⟩)
      fun ⟨_, _, _⟩ ⟨hx, hy, hz⟩ => ⟨hfill _ hx _ hy _ hz, hx.2, hy.2⟩
  have heq2 : stabilizedIngletonRegion (symErasurePMF p) ∩
      {t | t.1 ≤ symErasureInfo p ∧ t.2.1 ≤ symErasureInfo p} =
      {t | t.1 ∈ Icc 0 (symErasureInfo p) ∧ t.2.1 ∈ Icc 0 (symErasureInfo p) ∧ 0 ≤ t.2.2} :=
    Subset.antisymm (fun _ ⟨ht, hx, hy⟩ => ⟨⟨(hsnn _ ht).1, hx⟩, ⟨(hsnn _ ht).2.1, hy⟩,
      (hsnn _ ht).2.2⟩)
      fun ⟨_, _, _⟩ ⟨hx, hy, hz⟩ => ⟨vo _ (hfill _ hx _ hy _ hz),
        hx.2, hy.2⟩
  exact ⟨hQ, hmi, h000, fun x hx y hy => ⟨hez (hfill x hx y hy 0 le_rfl)
      fun _ h => (xs h).2.2,
    hez (vo _ (hfill x hx y hy 0 le_rfl)) fun _ h => (hsnn _ h).2.2⟩,
    heq1.trans heq2.symm, heq1⟩

private lemma zgi {α β : Type} [Fintype α] [Fintype β] {Q : α × β → ℝ} (hQ : IsJointPMF Q) :
    (mutualInfo Q, mutualInfo Q, 0) ∈ ingletonRegion (iidPairPMF Q 2) := by
  rcases zdv hQ with ⟨cY, cX, _⟩
  have h0 : (0, 0, 0) ∈ ingletonRegion (iidPairPMF Q 0) := by
    simpa [show mutualInfo (iidPairPMF Q 0) = 0 by
      unfold mutualInfo shannonEntropy iidPairPMF; simp [xa]]
      using wy (wd hQ 0)
  simpa using kv Q 1 cX (kv Q 0 cY h0)

private lemma zgy {p : ℝ} (hp : p ∈ Ico (497 / 1000) (1 / 2))
    {t : ℝ × ℝ × ℝ} (ht : t ∈ ingletonRegion (symErasurePMF p)) :
    ∃ t' ∈ ingletonRegion halfErasurePMF, 2 * p * t'.1 ≤ t.1 + entropyTerm (1 - 2 * p) ∧
      2 * p * t'.2.1 ≤ t.2.1 + entropyTerm (1 - 2 * p) ∧
      2 * p * t'.2.2 ≤ t.2.2 + binaryEntropy (1 - 2 * p) := by
  have hp_pos : 0 < p := by linarith [hp.1]
  have h2p : 0 < 2 * p := by linarith
  have hε : 0 < 1 - 2 * p := by linarith [hp.2]
  have hε_hi : 1 - 2 * p ≤ 3 / 500 := by linarith [hp.1]
  rcases ht with ⟨γ, δ, _, _, P, hP, hM, rfl⟩; rcases wi p with ⟨v00, v10, v01, v11⟩
  have hP00 : ∀ c d, P (0, 0, c, d) = 0 := fun c d =>
    (sum_eq_zero_iff_of_nonneg fun q _ => hP.1 (0, 0, q.1, q.2)).mp
      ((hM (0, 0)).trans v00) (c, d) (Finset.mem_univ _)
  let P' : Fin 2 × Fin 2 × γ × δ → ℝ := fun ω => if (ω.1, ω.2.1) = (1, 1) then 0 else P ω / (2 * p)
  have hP' : IsJointPMF P' := ⟨fun ω => by
      dsimp only [P']; split_ifs <;> [exact le_rfl; exact div_nonneg (hP.1 ω) h2p.le], by
    have h01 := (Fintype.sum_prod_type _).symm.trans ((hM (0, 1)).trans v01)
    have h10 := (Fintype.sum_prod_type _).symm.trans ((hM (1, 0)).trans v10)
    rw [← zo]; simp only [Fin.sum_univ_two, Fin.isValue, P', Prod.mk.injEq, Fin.zero_ne_one,
      and_self, and_false, false_and, ↓reduceIte, hP00, zero_div, sum_const_zero, add_zero,
      zero_add]
    simp_rw [div_eq_mul_inv, ← sum_mul]; rw [h01, h10]; have := hp_pos.ne'; field_simp; ring⟩
  have hM' : HasBaseMarginal halfErasurePMF P' := by
    rcases vy with ⟨u00, u10, u01, u11⟩
    have hp_ne : p ≠ 0 := hp_pos.ne'
    rintro ⟨a, b⟩; fin_cases a <;> fin_cases b
    · simp [P', hP00, u00]
    · simp only [Fin.zero_eta, Fin.mk_one, Fin.isValue, P', Prod.mk.injEq, Fin.zero_ne_one,
        false_and, ↓reduceIte, u01, div_eq_mul_inv, ← sum_mul, hM (0, 1), v01]; field_simp
    · simp only [Fin.zero_eta, Fin.mk_one, Fin.isValue, P', Prod.mk.injEq, Fin.zero_ne_one,
        and_false, ↓reduceIte, u10, div_eq_mul_inv, ← sum_mul, hM (1, 0), v10]; field_simp
    · simp [P', u11]
  have hkl : ∀ a A : ℝ, 0 ≤ a → 0 < A → a * log (A / a) ≤ A - a := fun a A ha hA => by
    rcases eq_or_lt_of_le ha with rfl | hap
    · simp [hA.le]
    · have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hA hap)) hap.le
      rwa [mul_sub, mul_div_cancel₀ _ hap.ne', mul_one] at this
  have hlog_sum : ∀ a b A B : ℝ, 0 ≤ a → 0 ≤ b → 0 < A → 0 < B → a * log (A / a) + b * log (B / b) ≤
        (a + b) * log ((A + B) / (a + b)) := fun a b A B ha hb hA hB => by
    rcases eq_or_lt_of_le (add_nonneg ha hb) with h0 | hab
    · rw [show a = 0 by linarith, show b = 0 by linarith]; simp
    · have hs : ∀ u U : ℝ, 0 ≤ u → 0 < U → u * log (U / u) ≤
          u * log ((A + B) / (a + b)) + (U * (a + b) / (A + B) - u) := fun u U hu hU => by
        rcases eq_or_lt_of_le hu with rfl | hup
        · simp only [div_zero, log_zero, mul_zero, zero_mul, sub_zero, zero_add]; positivity
        · have h := hkl u (U * (a + b) / (A + B)) hu (by positivity)
          have hl : log (U * (a + b) / (A + B) / u) = log (U / u) - log ((A + B) / (a + b)) := by
            rw [← log_div (div_pos hU hup).ne' (by positivity)]; congr 1; field_simp
          rw [hl, mul_sub] at h; linarith
      have := add_le_add (hs a A ha hA) (hs b B hb hB)
      have hc : A * (a + b) / (A + B) - a + (B * (a + b) / (A + B) - b) = 0 := by
        rw [← add_sub_add_comm, ← add_div, ← add_mul, mul_div_cancel_left₀ _ (add_pos hA hB).ne',
          sub_self]
      linarith
  have hcmi_cmp : ∀ {Γ : Type} [Fintype Γ] (T : Fin 2 × Fin 2 × Γ → ℝ),
      (∀ ω, 0 ≤ T ω) → (∀ c, T (0, 0, c) = 0) → (∑ c, T (1, 0, c)) = p →
      (∑ c, T (0, 1, c)) = p → (∑ c, T (1, 1, c)) = 1 - 2 * p →
      2 * p * condMutualInfo (fun abc : Fin 2 × Fin 2 × Γ =>
        if (abc.1, abc.2.1) = (1, 1) then 0 else T abc / (2 * p)) ≤
        condMutualInfo T + entropyTerm (1 - 2 * p) := by
    intro Γ _ T hT hT0 hs_sum ht_sum hr_sum; let ε := 1 - 2 * p
    let s : Γ → ℝ := fun c => T (1, 0, c); let b : Γ → ℝ := fun c => T (0, 1, c)
    let r : Γ → ℝ := fun c => T (1, 1, c)
    have hpt : ∀ c : Γ, (entropyTerm (s c) + entropyTerm (b c) - entropyTerm (s c + b c)) -
        (entropyTerm (s c + r c) + entropyTerm (b c + r c) - entropyTerm (r c) -
          entropyTerm (s c + b c + r c)) ≤
        r c * (1 + log ((1 + 3 * ε) / (4 * ε))) +
          ((s c + b c + 4 * r c) * ε / (1 + 3 * ε) - r c) := fun c => by
      have hs0 := hT (1, 0, c); have hb0 := hT (0, 1, c); have hr0 := hT (1, 1, c)
      rcases eq_or_lt_of_le hr0 with hr_z | hrp
      · have hrz : r c = 0 := hr_z.symm
        change _ ≤ r c * _ + ((s c + b c + 4 * r c) * ε / (1 + 3 * ε) - r c)
        simp only [hrz, qt, add_zero, sub_zero, zero_mul, mul_zero]
        rw [sub_self, zero_add]
        exact div_nonneg (mul_nonneg (add_nonneg hs0 hb0) hε.le) (by linarith)
      · let q := s c + b c; let w := q + r c
        have hw : 0 < w := by dsimp only [w, q]; linarith
        have hsr : 0 < s c + r c := by linarith
        have hbr : 0 < b c + r c := by linarith
        have hexp : ∀ u : ℝ, 0 ≤ u → entropyTerm u - entropyTerm (u + r c) =
            u * log ((u + r c) / u) + r c * log (u + r c) := fun u hu => by
          rcases eq_or_lt_of_le hu with rfl | hup
          · simp [entropyTerm]
          · unfold entropyTerm; rw [log_div (by linarith) hup.ne']; ring
        have h1 : (entropyTerm (s c) - entropyTerm (s c + r c)) +
            (entropyTerm (b c) - entropyTerm (b c + r c)) - (entropyTerm q - entropyTerm w) =
            (s c * log ((s c + r c) / s c) + b c * log ((b c + r c) / b c) -
              q * log (w / q)) + r c * log ((s c + r c) * (b c + r c) / w) := by
          rw [hexp _ hs0, hexp _ hb0, hexp q (add_nonneg hs0 hb0),
            log_div (mul_pos hsr hbr).ne' hw.ne', log_mul hsr.ne' hbr.ne']; ring
        have h2 : s c * log ((s c + r c) / s c) + b c * log ((b c + r c) / b c) -
            q * log (w / q) ≤ r c := by
          rcases eq_or_lt_of_le (add_nonneg hs0 hb0) with hq0 | hqp
          · have hsz : s c = 0 := by linarith
            have hbz : b c = 0 := by linarith
            have hqz : q = 0 := hq0.symm
            rw [hsz, hbz, hqz]
            simp only [zero_add, div_zero, log_zero, mul_zero, add_zero, sub_self]
            exact hrp.le
          · have hls := hlog_sum (s c) (b c) (s c + r c) (b c + r c) hs0 hb0 hsr hbr
            rw [show s c + r c + (b c + r c) = w + r c by dsimp only [w, q]; ring] at hls
            have hd : q * log ((w + r c) / q) - q * log (w / q) = q * log ((w + r c) / w) := by
              rw [← mul_sub, ← log_div (div_pos (add_pos hw hrp) hqp).ne' (div_pos hw hqp).ne']
              congr 2; dsimp only [r]; have := hw.ne'; have := hqp.ne'; field_simp
            have hub : q * log ((w + r c) / w) ≤ q * r c / w := by
              have h := mul_le_mul_of_nonneg_left
                (log_le_sub_one_of_pos (div_pos (add_pos hw hrp) hw)) hqp.le
              have he : (w + r c) / w - 1 = r c / w := by
                rw [add_div, div_self hw.ne', add_sub_cancel_left]
              rwa [he, ← mul_div_assoc] at h
            have hqr : q * r c / w ≤ r c := (div_le_iff₀ hw).mpr (by dsimp [w]; nlinarith)
            linarith
        have h3 : (s c + r c) * (b c + r c) / w ≤ (q + 4 * r c) / 4 := by
          rw [div_le_div_iff₀ hw (by norm_num)]
          nlinarith [sq_nonneg (s c - b c), show w = s c + b c + r c from rfl,
            show q = s c + b c from rfl]
        have h4 : r c * log ((s c + r c) * (b c + r c) / w) + entropyTerm (r c) ≤
            r c * log ((q + 4 * r c) / (4 * r c)) := by
          unfold entropyTerm
          rw [show r c * log ((s c + r c) * (b c + r c) / w) + -r c * log (r c) =
              r c * log (((s c + r c) * (b c + r c) / w) / r c) by
              rw [log_div (by positivity) hrp.ne']; ring,
            show (q + 4 * r c) / (4 * r c) = ((q + 4 * r c) / 4) / r c by ring]
          exact mul_le_mul_of_nonneg_left
            (log_le_log (by positivity) (div_le_div_of_nonneg_right h3 hrp.le)) hrp.le
        have h5 := hkl (r c) ((q + 4 * r c) * ε / (1 + 3 * ε)) hrp.le (by positivity)
        rw [show log ((q + 4 * r c) * ε / (1 + 3 * ε) / r c) =
            log ((q + 4 * r c) / (4 * r c)) - log ((1 + 3 * ε) / (4 * ε)) by
            rw [← log_div (by positivity) (by positivity)]; congr 1; field_simp] at h5
        dsimp only [w, q] at h1 h4 h5; linarith
    have hexp_lhs : 2 * p * condMutualInfo (fun abc : Fin 2 × Fin 2 × Γ =>
        if (abc.1, abc.2.1) = (1, 1) then 0 else T abc / (2 * p)) =
        ∑ c, (entropyTerm (s c) + entropyTerm (b c) - entropyTerm (s c + b c)) := by
      unfold condMutualInfo
      have h12 : ∀ f : Fin 2 × Γ → ℝ, (∀ q, 0 ≤ f q) →
          (∀ c, (f (0, c) = b c ∧ f (1, c) = s c) ∨ (f (0, c) = s c ∧ f (1, c) = b c)) →
          2 * p * shannonEntropy (fun q => f q / (2 * p)) =
            (∑ c, (entropyTerm (s c) + entropyTerm (b c))) - entropyTerm (2 * p) := by
        intro f hf hfs
        rw [kg h2p hf (by
            rw [Fintype.sum_prod_type, Fin.sum_univ_two, ← sum_add_distrib,
              show (∑ c, (f (0, c) + f (1, c))) = ∑ c, (s c + b c) from
                sum_congr rfl fun c _ => (hfs c).elim (fun h => by rw [h.1, h.2, add_comm])
                  (fun h => by rw [h.1, h.2]), sum_add_distrib, hs_sum, ht_sum]; ring),
          Fintype.sum_prod_type, Fin.sum_univ_two, ← sum_add_distrib]
        exact congrArg (· - _) (sum_congr rfl fun c _ => (hfs c).elim
          (fun h => by rw [h.1, h.2, add_comm]) (fun h => by rw [h.1, h.2]))
      have e1 : (fun ac : Fin 2 × Γ => ∑ j : Fin 2,
          if (ac.1, j) = (1, 1) then 0 else T (ac.1, j, ac.2) / (2 * p)) =
          fun ac => (if ac.1 = 0 then b ac.2 else s ac.2) / (2 * p) := by
        ext ⟨i, c⟩; fin_cases i <;> simp [Fin.sum_univ_two, hT0 c, s, b]
      have e2 : (fun bc : Fin 2 × Γ => ∑ i : Fin 2,
          if (i, bc.1) = (1, 1) then 0 else T (i, bc.1, bc.2) / (2 * p)) =
          fun bc => (if bc.1 = 0 then s bc.2 else b bc.2) / (2 * p) := by
        ext ⟨j, c⟩; fin_cases j <;> simp [Fin.sum_univ_two, hT0 c, s, b]
      have e3 : (fun abc : Fin 2 × Fin 2 × Γ =>
          if (abc.1, abc.2.1) = (1, 1) then 0 else T abc / (2 * p)) =
          fun abc => (if (abc.1, abc.2.1) = (1, 1) then 0 else T abc) / (2 * p) := by
        ext abc; split_ifs <;> simp
      have e4 : (fun c : Γ => ∑ ab : Fin 2 × Fin 2,
          if (ab.1, ab.2) = (1, 1) then 0 else T (ab.1, ab.2, c) / (2 * p)) =
          fun c => (s c + b c) / (2 * p) := by
        ext c; simp [Fintype.sum_prod_type, Fin.sum_univ_two, hT0 c, s, b, add_div, add_comm]
      have r1 := h12 (fun ac => if ac.1 = 0 then b ac.2 else s ac.2)
        (fun ⟨i, c⟩ => by fin_cases i <;> [exact hT (0, 1, c); exact hT (1, 0, c)])
        (fun _ => Or.inl ⟨rfl, rfl⟩)
      have r2 := h12 (fun bc => if bc.1 = 0 then s bc.2 else b bc.2)
        (fun ⟨j, c⟩ => by fin_cases j <;> [exact hT (1, 0, c); exact hT (0, 1, c)])
        (fun _ => Or.inr ⟨rfl, rfl⟩)
      have r3 : 2 * p * shannonEntropy (fun abc : Fin 2 × Fin 2 × Γ =>
          (if (abc.1, abc.2.1) = (1, 1) then 0 else T abc) / (2 * p)) =
          (∑ c, (entropyTerm (b c) + entropyTerm (s c))) - entropyTerm (2 * p) := by
        rw [kg h2p (fun abc => by split_ifs <;> [exact le_rfl; exact hT abc])
          (by rw [← zk]; simp only [Fin.sum_univ_two, Fin.isValue, Prod.mk.injEq,
                Fin.zero_ne_one, and_self, and_false, false_and, ↓reduceIte, hT0, sum_add_distrib,
                sum_const_zero]; linarith),
          ← zk]; simp [Fin.sum_univ_two, hT0, qt, s, b, ← sum_add_distrib]
      have r4 := kg h2p (f := fun c => s c + b c)
        (fun c => add_nonneg (hT (1, 0, c)) (hT (0, 1, c)))
        (by rw [sum_add_distrib, hs_sum, ht_sum]; ring)
      dsimp only; rw [mul_sub, mul_sub, mul_add, e1, e2, e3, e4, r1, r2, r3, r4, sum_sub_distrib]
      simp_rw [show ∀ c, entropyTerm (b c) + entropyTerm (s c) =
        entropyTerm (s c) + entropyTerm (b c) from fun _ => add_comm _ _]; ring
    have hexp_rhs : condMutualInfo T = ∑ c, (entropyTerm (s c + r c) +
        entropyTerm (b c + r c) - entropyTerm (r c) - entropyTerm (s c + b c + r c)) := by
      unfold condMutualInfo shannonEntropy
      simp only [Fintype.sum_prod_type, Fin.sum_univ_two, Fin.isValue, hT0, zero_add, qt,
        sum_add_distrib, sum_sub_distrib, sum_const_zero]
      have h4 : (∑ c, entropyTerm (T (1, 0, c) + (T (0, 1, c) + T (1, 1, c)))) =
          ∑ c, entropyTerm (s c + b c + r c) :=
        sum_congr rfl fun c _ => congrArg entropyTerm (by dsimp [s, b, r]; ring)
      rw [h4]; dsimp only [s, b, r]; ring
    have hsum := sum_le_sum fun c (_ : c ∈ Finset.univ) => hpt c
    have hrhs : (∑ c, (r c * (1 + log ((1 + 3 * ε) / (4 * ε))) +
        ((s c + b c + 4 * r c) * ε / (1 + 3 * ε) - r c))) =
        ε * (1 + log ((1 + 3 * ε) / (4 * ε))) + ((p + p + 4 * ε) * ε * (1 + 3 * ε)⁻¹ - ε) := by
      simp only [div_eq_mul_inv, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum]
      dsimp only [s, b, r] at *; rw [hs_sum, ht_sum, hr_sum]
    rw [hrhs] at hsum; simp only [sum_sub_distrib, sum_add_distrib] at hsum
    have hzr : (p + p + 4 * ε) * ε * (1 + 3 * ε)⁻¹ - ε = 0 := by
      rw [show p + p + 4 * ε = 1 + 3 * ε by dsimp only [ε]; ring, mul_comm (1 + 3 * ε),
        mul_inv_cancel_right₀ (by positivity), sub_self]
    have hln : ε * (1 + log ((1 + 3 * ε) / (4 * ε))) ≤ entropyTerm ε := by
      have h13 : 0 < 1 + 3 * ε := by linarith
      rw [log_div h13.ne' (mul_pos (by norm_num) hε).ne', log_mul (by norm_num) hε.ne',
        show log (1 + 3 * ε) - (log 4 + log ε) = log (1 + 3 * ε) - log 4 - log ε by ring,
        ← log_div h13.ne' (by norm_num : (4 : ℝ) ≠ 0)]; unfold entropyTerm
      have hle := log_le_log (by positivity) (show (1 + 3 * ε) / 4 ≤ 1 / 3 by dsimp [ε]; linarith)
      rw [one_div, log_inv] at hle; nlinarith [qcl.1]
    rw [hexp_lhs, hexp_rhs]; simp only [sum_sub_distrib, sum_add_distrib]
    dsimp only [s, b, r, ε] at *; linarith
  have hmi_cmp : 2 * p * mutualInfo (fun cd : γ × δ =>
      ∑ ab : Fin 2 × Fin 2, P' (ab.1, ab.2, cd.1, cd.2)) ≤
      mutualInfo (fun cd : γ × δ => ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, cd.1, cd.2)) +
        binaryEntropy (1 - 2 * p) := by
    let E : γ × δ × Fin 2 → ℝ := fun q =>
      if q.2.2 = 0 then P (1, 0, q.1, q.2.1) + P (0, 1, q.1, q.2.1) else P (1, 1, q.1, q.2.1)
    have hE_nn : ∀ ω, 0 ≤ E ω := fun ω => by
      dsimp only [E]; split_ifs <;> [exact add_nonneg (hP.1 _) (hP.1 _); exact hP.1 _]
    have hE0 : (∑ cd : γ × δ, E (cd.1, cd.2, 0)) = 2 * p := by
      simp only [E, ↓reduceIte, sum_add_distrib, hM (1, 0), hM (0, 1), v10, v01]; ring
    have hE1 : (∑ cd : γ × δ, E (cd.1, cd.2, 1)) = 1 - 2 * p := by
      simp only [E, one_ne_zero, ↓reduceIte, hM (1, 1), v11]
    have hEs : ∑ ω, E ω = 1 := by
      rw [← zk]; simp_rw [Fin.sum_univ_two, sum_add_distrib]
      rw [← Fintype.sum_prod_type (fun q : γ × δ => E (q.1, q.2, 0)),
          ← Fintype.sum_prod_type (fun q : γ × δ => E (q.1, q.2, 1)), hE0, hE1]; ring
    have hfib := zdt hE_nn
    rw [Fin.sum_univ_two, hE0, hE1] at hfib
    have hf1 : 0 ≤ (1 - 2 * p) * mutualInfo (fun cd : γ × δ => E (cd.1, cd.2, 1) / (1 - 2 * p)) :=
      mul_nonneg hε.le (vl ⟨fun _ => div_nonneg (hE_nn _) hε.le, by
        simp_rw [div_eq_mul_inv, ← sum_mul, hE1, mul_inv_cancel₀ hε.ne']⟩)
    have hHe : shannonEntropy (fun e : Fin 2 => ∑ cd : γ × δ, E (cd.1, cd.2, e)) =
        binaryEntropy (1 - 2 * p) := by
      unfold shannonEntropy binaryEntropy
      rw [Fin.sum_univ_two]; dsimp only
      rw [hE0, hE1, show 1 - (1 - 2 * p) = 2 * p by ring, add_comm]
    have hid : mutualInfo (fun cd : γ × δ => ∑ e, E (cd.1, cd.2, e)) +
        binaryEntropy (1 - 2 * p) - condMutualInfo E =
        mutualInfo (fun ce : γ × Fin 2 => ∑ d, E (ce.1, d, ce.2)) +
          mutualInfo (fun de : δ × Fin 2 => ∑ c, E (c, de.1, de.2)) +
          (shannonEntropy E - shannonEntropy (fun cd : γ × δ => ∑ e, E (cd.1, cd.2, e))) := by
      rw [← hHe]; unfold mutualInfo condMutualInfo
      have ec : (fun c => ∑ d, ∑ e, E (c, d, e)) = fun c => ∑ e, ∑ d, E (c, d, e) :=
        funext fun _ => sum_comm
      have ed : (fun d => ∑ c, ∑ e, E (c, d, e)) = fun d => ∑ e, ∑ c, E (c, d, e) :=
        funext fun _ => sum_comm
      have ee1 : (fun e => ∑ c, ∑ d, E (c, d, e)) = fun e => ∑ cd : γ × δ, E (cd.1, cd.2, e) :=
        funext fun e => (Fintype.sum_prod_type fun cd : γ × δ => E (cd.1, cd.2, e)).symm
      have ee2 : (fun e => ∑ d, ∑ c, E (c, d, e)) = fun e => ∑ cd : γ × δ, E (cd.1, cd.2, e) :=
        funext fun e => sum_comm.trans (congrFun ee1 e)
      dsimp only; rw [ec, ed, ee1, ee2]; ring
    have hm1 := vl (W := fun ce : γ × Fin 2 => ∑ d, E (ce.1, d, ce.2))
      ⟨fun _ => sum_nonneg fun _ _ => hE_nn _, by
        rw [Fintype.sum_prod_type, show (∑ c, ∑ e, ∑ d, E (c, d, e)) =
          ∑ c, ∑ d, ∑ e, E (c, d, e) from sum_congr rfl fun _ _ => sum_comm, zk E, hEs]⟩
    have hm2 := vl (W := fun de : δ × Fin 2 => ∑ c, E (c, de.1, de.2))
      ⟨fun _ => sum_nonneg fun _ _ => hE_nn _, by
        rw [Fintype.sum_prod_type, show (∑ d, ∑ e, ∑ c, E (c, d, e)) =
          ∑ d, ∑ c, ∑ e, E (c, d, e) from sum_congr rfl fun _ _ => sum_comm,
          sum_comm, zk E, hEs]⟩
    have hce : 0 ≤ shannonEntropy E -
        shannonEntropy (fun cd : γ × δ => ∑ e, E (cd.1, cd.2, e)) := by
      unfold shannonEntropy
      rw [← zk, Fintype.sum_prod_type, ← sum_sub_distrib]
      refine sum_nonneg fun c _ => ?_
      rw [← sum_sub_distrib]; refine sum_nonneg fun d _ => ?_
      have hsub : ∀ {u v : ℝ}, 0 ≤ u → 0 ≤ v →
          entropyTerm (u + v) ≤ entropyTerm u + entropyTerm v := fun {u v} hu hv => by
        rcases eq_or_lt_of_le hu with rfl | pu; · simp [qt]
        rcases eq_or_lt_of_le hv with rfl | pv; · simp [qt]
        unfold entropyTerm
        have lu := mul_le_mul_of_nonneg_left (log_le_log pu (by linarith : u ≤ u + v)) pu.le
        have lv := mul_le_mul_of_nonneg_left (log_le_log pv (by linarith : v ≤ u + v)) pv.le
        linarith
      simpa only [Fin.sum_univ_two, sub_nonneg] using hsub (hE_nn (c, d, 0)) (hE_nn (c, d, 1))
    rw [show (fun cd : γ × δ => ∑ ab : Fin 2 × Fin 2, P' (ab.1, ab.2, cd.1, cd.2)) =
          fun cd => E (cd.1, cd.2, 0) / (2 * p) by
          ext cd; simp [Fintype.sum_prod_type, Fin.sum_univ_two, P', E, hP00, add_div, add_comm],
      show (fun cd : γ × δ => ∑ ab : Fin 2 × Fin 2, P (ab.1, ab.2, cd.1, cd.2)) =
          fun cd => ∑ e, E (cd.1, cd.2, e) by
          ext cd; simp [Fintype.sum_prod_type, Fin.sum_univ_two, E, hP00]; ring]
    linarith
  have hsd : ∀ {Γ Δ : Type} [Fintype Δ] (F : Fin 2 × Fin 2 × Γ × Δ → ℝ),
      (fun abc : Fin 2 × Fin 2 × Γ => ∑ d : Δ,
        if (abc.1, abc.2.1) = (1, 1) then 0 else F (abc.1, abc.2.1, abc.2.2, d) / (2 * p)) =
      fun abc => if (abc.1, abc.2.1) = (1, 1) then 0
        else (∑ d, F (abc.1, abc.2.1, abc.2.2, d)) / (2 * p) := fun F => by
    ext abc; split_ifs <;> simp [div_eq_mul_inv, ← sum_mul]
  refine ⟨ingletonTriple P', ⟨γ, δ, inferInstance, inferInstance, P', hP', hM', rfl⟩,
    ?_, ?_, hmi_cmp⟩
  · change 2 * p * condMutualInfo (fun abc => ∑ d, P' (abc.1, abc.2.1, abc.2.2, d)) ≤ _
    rw [hsd P]; exact hcmi_cmp _ (fun _ => sum_nonneg fun _ _ => hP.1 _)
      (fun c => sum_eq_zero fun d _ => hP00 c d)
      ((Fintype.sum_prod_type _).symm.trans ((hM (1, 0)).trans v10))
      ((Fintype.sum_prod_type _).symm.trans ((hM (0, 1)).trans v01))
      ((Fintype.sum_prod_type _).symm.trans ((hM (1, 1)).trans v11))
  · change 2 * p * condMutualInfo (fun abd => ∑ c, P' (abd.1, abd.2.1, c, abd.2.2)) ≤ _
    rw [hsd (fun q => P (q.1, q.2.1, q.2.2.2, q.2.2.1))]
    exact hcmi_cmp _ (fun _ => sum_nonneg fun _ _ => hP.1 _)
      (fun d => sum_eq_zero fun c _ => hP00 c d)
      (sum_comm.trans ((Fintype.sum_prod_type _).symm.trans ((hM (1, 0)).trans v10)))
      (sum_comm.trans ((Fintype.sum_prod_type _).symm.trans ((hM (0, 1)).trans v01)))
      (sum_comm.trans ((Fintype.sum_prod_type _).symm.trans ((hM (1, 1)).trans v11)))

private lemma zgs {p : ℝ} (hp : p ∈ Icc (497 / 1000) (1 / 2)) :
    (symErasureInfo p / 2 + entropyTerm (1 - 2 * p)) / (2 * p) < halfCoordMap (33 / 50) ∧
    3 / 1000 < 2 * p * halfEnvelopeFormula (33 / 50) (33 / 50) - binaryEntropy (1 - 2 * p) := by
  have hl2 := ve
  have heh : 69314707 / 200000000 < entropyTerm (1 / 2) ∧
      entropyTerm (1 / 2) < 69314719 / 200000000 := by
    rw [xu]; exact ⟨by linarith [hl2.1], by linarith [hl2.2]⟩
  have e503 := xd (-1) 0 0 (3 / 1003) (503 / 1000)
    (3456439 / 10000000) (3456441 / 10000000)
  have e006 := xd (-2) 1 (-3) 0 (3 / 500) (306959 / 10000000) (306960 / 10000000)
  have e994 := xd 0 0 0 (-3 / 997) (497 / 500) (59819 / 10000000) (59820 / 10000000)
  have ea := xd 5 (-5) 1 (19 / 16019) (33 / 50) (2742397 / 10000000) (2742408 / 10000000)
  have eb := xd 7 (-1) (-3) (-1 / 511) (17 / 50)
    (3667949 / 10000000) (3667956 / 10000000)
  have es := xd (-1) 2 (-2) 0 (9 / 50) (3086636 / 10000000) (3086638 / 10000000)
  have em := xd 2 0 (-2) 0 (4 / 25) (2932129 / 10000000) (2932131 / 10000000)
  have hF33 : 365545 / 1000000 < halfCoordMap (33 / 50) := by
    unfold halfCoordMap; rw [show (33 : ℝ) / 50 - 1 / 2 = 4 / 25 by norm_num]
    linarith [em.1, heh.1, ea.2]
  have hG33 : 40405 / 1000000 < halfEnvelopeFormula (33 / 50) (33 / 50) := by
    unfold halfEnvelopeFormula binaryEntropy
    rw [if_pos (by norm_num)]; norm_num only
    have := ea.1; have := eb.1; have := es.2; have := em.2; have := heh.2
    norm_num only at *; linarith
  have hrp : ∀ q ∈ Icc (497 / 1000 : ℝ) (1 / 2), symErasureInfo q / 2 + entropyTerm (1 - 2 * q) =
        entropyTerm (1 - q) + entropyTerm (1 - 2 * q) / 2 := by
    intro q hq; unfold symErasureInfo binaryEntropy
    have : entropyTerm (2 * q) = 2 * entropyTerm q - 2 * q * log 2 := by
      rw [zy (by norm_num) (by linarith [hq.1])]; unfold entropyTerm; ring
    linarith
  have hnum_le : entropyTerm (1 - p) + entropyTerm (1 - 2 * p) / 2 ≤
      entropyTerm (503 / 1000) + entropyTerm (3 / 500) / 2 := by
    rcases eq_or_lt_of_le hp.1 with rfl | hgt
    · norm_num
    · set φ : ℝ → ℝ := fun q => -(entropyTerm (1 - q) + entropyTerm (1 - 2 * q) / 2)
      have hcont : ContinuousOn φ (Icc (497 / 1000) p) :=
        ((xn.comp (continuousOn_const.sub continuousOn_id)
          fun q hq => show 0 ≤ 1 - q by linarith [hq.2, hp.2]).add
          ((xn.comp (continuousOn_const.sub (continuousOn_const.mul continuousOn_id))
            fun q hq => show 0 ≤ 1 - 2 * q by linarith [hq.2, hp.2]).div_const 2)).neg
      have hm := xh (a := 497 / 1000) (b := p) hcont (fun q hq => by
          have d1 := (xk (show 0 < 1 - q by linarith [hq.2, hp.2])).comp q
            ((hasDerivAt_id q).const_sub 1)
          have d2 := ((xk (show 0 < 1 - 2 * q by linarith [hq.2, hp.2])).comp q
            (((hasDerivAt_id q).const_mul (2 : ℝ)).const_sub 1)).div_const (2 : ℝ)
          exact (d1.add d2).neg)
        (fun q hq => by
          have h1 : log (1 - q) < 0 := log_neg (by linarith [hq.2, hp.2]) (by linarith [hq.1])
          have h2 : log (1 - 2 * q) < -3 := by
            have hle := log_le_log (by linarith [hq.2, hp.2])
              (show 1 - 2 * q ≤ 1 / 125 by linarith [hq.1])
            rw [one_div, log_inv, show (125 : ℝ) = 5 ^ 3 by norm_num, log_pow] at hle
            norm_num at hle; linarith [zbd.1]
          linarith)
        ⟨le_rfl, hgt.le⟩ ⟨hgt.le, le_rfl⟩ hgt
      simp only [φ] at hm
      rw [show (1 : ℝ) - 497 / 1000 = 503 / 1000 by norm_num,
        show (1 : ℝ) - 2 * (497 / 1000) = 3 / 500 by norm_num] at hm
      linarith
  have hbin_le : binaryEntropy (1 - 2 * p) ≤ binaryEntropy (3 / 500) := by
    have hu : 1 - 2 * p ≤ 3 / 500 := by linarith [hp.1]
    rcases eq_or_lt_of_le hu with he | hlt
    · rw [he]
    · have hm := xh (a := 1 - 2 * p) (b := 3 / 500)
        (zcu.mono fun w hw => ⟨by linarith [hw.1, hp.2], by linarith [hw.2]⟩)
        (fun w hw => zey (by linarith [hw.1, hp.2]) (by linarith [hw.2]))
        (fun w hw => log_pos ((one_lt_div (by linarith [hw.1, hp.2])).mpr
          (by linarith [hw.2])))
        ⟨le_rfl, hlt.le⟩ ⟨hlt.le, le_rfl⟩ hlt
      exact hm.le
  refine ⟨?_, ?_⟩
  · rw [hrp p hp, div_lt_iff₀ (by linarith [hp.1])]
    have : 497 / 500 * (365545 / 1000000) ≤ 2 * p * halfCoordMap (33 / 50) :=
      mul_le_mul (by linarith [hp.1]) hF33.le (by norm_num) (by linarith [hp.1])
    linarith [hnum_le, e503.2, e006.2]
  · have h1 : 497 / 500 * (40405 / 1000000) ≤ 2 * p * halfEnvelopeFormula (33 / 50) (33 / 50) :=
      mul_le_mul (by linarith [hp.1]) hG33.le (by norm_num) (by linarith [hp.1])
    unfold binaryEntropy at hbin_le ⊢
    have := e006.2; have := e994.2; norm_num only at *; linarith

/-- Strict non-stabilization for non-mutually-deterministic symmetric binary erasure pairs
(answering Section 9(b) of Csirmaz and Csirmaz, `arXiv:2612.04559v1`, p. 30): for every
`p ∈ [497 / 1000, 1 / 2]` (non-mutually-deterministic whenever `p < 1 / 2`), the midpoint
`(r_p / 2, r_p / 2, 0)` lies in `(1 / 2) W(Q_p^2)` (so `z*_p(r_p / 2, r_p / 2) = 0`), whereas
`z_p(r_p / 2, r_p / 2) ≥ 2 p G(33 / 50, 33 / 50) - h(1 - 2 p) > 3 / 1000`, and both `W_p` and
`closure W_p` are strict subsets of `W*_p` (so `W_p ≠ W*_p`). -/
theorem sym_erasure_high_p_non_stabilization {p : ℝ} (hp : p ∈ Icc (497 / 1000) (1 / 2)) :
    IsJointPMF (symErasurePMF p) ∧
    (p < 1 / 2 → ¬ IsMutuallyDeterministic (symErasurePMF p)) ∧
    (symErasureInfo p / 2, symErasureInfo p / 2, 0) ∈
      scaleTriple (1 / 2) '' ingletonRegion (iidPairPMF (symErasurePMF p) 2) ∧
    stabilizedLowerEnvelope (symErasurePMF p) (symErasureInfo p / 2) (symErasureInfo p / 2) = 0 ∧
    2 * p * halfEnvelopeFormula (33 / 50) (33 / 50) - binaryEntropy (1 - 2 * p) ≤
      lowerEnvelope (symErasurePMF p) (symErasureInfo p / 2) (symErasureInfo p / 2) ∧
    3 / 1000 < 2 * p * halfEnvelopeFormula (33 / 50) (33 / 50) - binaryEntropy (1 - 2 * p) ∧
    closure (ingletonRegion (symErasurePMF p)) ⊂ stabilizedIngletonRegion (symErasurePMF p) ∧
    ingletonRegion (symErasurePMF p) ≠ stabilizedIngletonRegion (symErasurePMF p) := by
  have hQ := zfd (by linarith [hp.1]) hp.2
  have hmi := zhd (show 0 ≤ p by linarith [hp.1])
  have hndet : p < 1 / 2 → ¬ IsMutuallyDeterministic (symErasurePMF p) := fun hlt hd => by
    rcases wi p with ⟨_, v10, _, v11⟩
    exact Fin.zero_ne_one (hd.1 1 0 1 (by rw [v10]; linarith [hp.1]) (by rw [v11]; linarith))
  have h2mem : (symErasureInfo p / 2, symErasureInfo p / 2, 0) ∈
      scaleTriple (1 / 2) '' ingletonRegion (iidPairPMF (symErasurePMF p) 2) :=
    ⟨(mutualInfo (symErasurePMF p), mutualInfo (symErasurePMF p), 0), zgi hQ,
      by ext <;> simp [scaleTriple, hmi] <;> ring⟩
  have hstar_mem : (symErasureInfo p / 2, symErasureInfo p / 2, 0) ∈
      stabilizedIngletonRegion (symErasurePMF p) := by
    rcases h2mem with ⟨u, hu, heq⟩
    have hm := zfk (n := 2) (by omega) hu
    rwa [show ((2 : ℕ) : ℝ)⁻¹ = 1 / 2 by norm_num, heq] at hm
  have hnn : ∀ z ∈ {z | (symErasureInfo p / 2, symErasureInfo p / 2, z) ∈
      stabilizedIngletonRegion (symErasurePMF p)}, 0 ≤ z := fun z hz =>
    (closure_minimal (s := ⋃ (n : ℕ) (_ : 1 ≤ n),
        scaleTriple (n : ℝ)⁻¹ '' ingletonRegion (iidPairPMF (symErasurePMF p) n))
      (t := {w : ℝ × ℝ × ℝ | 0 ≤ w.2.2}) (fun _ hw => by
        rcases Set.mem_iUnion.mp hw with ⟨n, hw⟩
        rcases Set.mem_iUnion.mp hw with ⟨_, _, hu, rfl⟩
        exact mul_nonneg (inv_nonneg.mpr (Nat.cast_nonneg n)) (xs hu).2.2)
      (isClosed_le continuous_const (continuous_snd.comp continuous_snd))) hz
  rcases zgs hp with ⟨hxm_lt, hlb_pos⟩
  let LB := 2 * p * halfEnvelopeFormula (33 / 50) (33 / 50) - binaryEntropy (1 - 2 * p)
  let δ := p * (halfCoordMap (33 / 50) - (symErasureInfo p / 2 + entropyTerm (1 - 2 * p)) / (2 * p))
  have hδ : 0 < δ := mul_pos (by linarith [hp.1]) (sub_pos.mpr hxm_lt)
  have hhalf_lb : ∀ t' ∈ ingletonRegion halfErasurePMF, t'.1 ≤ halfCoordMap (33 / 50) →
      t'.2.1 ≤ halfCoordMap (33 / 50) → halfEnvelopeFormula (33 / 50) (33 / 50) ≤ t'.2.2 := by
    intro t' ht' hx33 hy33; have hc : (33 / 50 : ℝ) ∈ Icc (1 / 2) 1 := by norm_num
    rcases zed vq
      vh ht' with ⟨hx, hy, _⟩
    rw [hal2] at hx hy
    have heq := (conjecture_two_half_erasure_envelope _ _
      (qs hy) (qs hx)).1
    rw [zm hy, zm hx] at heq
    have hm : ∀ {u}, u ∈ Icc 0 (log 2) → u ≤ halfCoordMap (33 / 50) →
        halfCoordInv u ≤ 33 / 50 := fun hu hle =>
      xb hc ▸ xp.monotoneOn hu (xt hc) hle
    exact (zct (qs hy) hc (hm hy hy33)
      (qs hx) hc (hm hx hx33)).trans
      (heq ▸ csInf_le (zdo _ _ _) ht')
  have hnbhd : ∀ t ∈ ingletonRegion (symErasurePMF p),
      t.1 ≤ symErasureInfo p / 2 + δ → t.2.1 ≤ symErasureInfo p / 2 + δ → LB ≤ t.2.2 := by
    intro t ht htx hty; have hp0 : 0 < 2 * p := by linarith [hp.1]
    have hcl : ∀ {w}, w ≤ symErasureInfo p / 2 + δ →
        (w + entropyTerm (1 - 2 * p)) / (2 * p) ≤ halfCoordMap (33 / 50) := fun {w} hw =>
      (div_le_iff₀ hp0).mpr (by
        have := mul_div_cancel₀ (symErasureInfo p / 2 + entropyTerm (1 - 2 * p)) hp0.ne'
        dsimp [δ] at hw; nlinarith)
    obtain ⟨t', ht', hx', hy', hz'⟩ : ∃ t' ∈ ingletonRegion halfErasurePMF,
        2 * p * t'.1 ≤ t.1 + entropyTerm (1 - 2 * p) ∧
        2 * p * t'.2.1 ≤ t.2.1 + entropyTerm (1 - 2 * p) ∧
        2 * p * t'.2.2 ≤ t.2.2 + binaryEntropy (1 - 2 * p) :=
      (eq_or_lt_of_le hp.2).elim (fun h => ⟨t, by
          rwa [h, show symErasurePMF (1 / 2) = halfErasurePMF from funext fun ⟨a, b⟩ => by
            fin_cases a <;> fin_cases b <;> simp [symErasurePMF, halfErasurePMF]] at ht,
        by simp [h, qt], by simp [h, qt],
        by simp [h, binaryEntropy, qt, xa]⟩)
        fun hlt => zgy ⟨hp.1, hlt⟩ ht
    have h2p : 0 < 2 * p := by linarith [hp.1]
    have := mul_le_mul_of_nonneg_left (hhalf_lb t' ht'
      (((le_div_iff₀' h2p).mpr hx').trans (hcl htx))
      (((le_div_iff₀' h2p).mpr hy').trans (hcl hty))) h2p.le
    dsimp [LB]; linarith
  have hrp_nn : 0 ≤ symErasureInfo p := hmi ▸ vl hQ
  have hnot_cl : (symErasureInfo p / 2, symErasureInfo p / 2, 0) ∉
      closure (ingletonRegion (symErasurePMF p)) := fun hcl => by
    obtain ⟨t, ht, hdt⟩ := Metric.mem_closure_iff.mp hcl (min δ (3 /
      1000)) (lt_min hδ (by norm_num))
    simp only [Prod.dist_eq, Real.dist_eq, max_lt_iff, lt_min_iff] at hdt
    linarith [hnbhd t ht (by linarith [(abs_lt.mp hdt.1.1).1])
      (by linarith [(abs_lt.mp hdt.1.2.1).1]), (abs_lt.mp hdt.2.2.2).1, hlb_pos]
  exact ⟨hQ, hndet, h2mem, le_antisymm (csInf_le ⟨0, hnn⟩ hstar_mem) (le_csInf ⟨0, hstar_mem⟩ hnn),
    le_csInf ⟨_, wk hQ (zdv hQ).2.2 (by linarith)
      (by linarith) (by linarith) (by linarith) le_rfl⟩ fun _ hz => hnbhd _ hz (by linarith)
      (by linarith), hlb_pos,
    ssubset_iff_subset_ne.mpr ⟨closure_minimal (vo _)
      isClosed_closure,
      fun he => hnot_cl (he.symm ▸ hstar_mem)⟩,
    fun he => hnot_cl (subset_closure (he.symm ▸ hstar_mem))⟩

end StabilizationAndSectionNine

end Arxiv261204559

end
