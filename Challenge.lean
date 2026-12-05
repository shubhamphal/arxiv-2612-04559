module

public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

@[expose] public section

namespace Arxiv261204559

noncomputable def entropyTerm (x : ℝ) : ℝ :=
  -x * Real.log x

noncomputable def binaryEntropy (x : ℝ) : ℝ :=
  entropyTerm x + entropyTerm (1 - x)

def IsJointPMF {α : Type*} [Fintype α] (P : α → ℝ) : Prop :=
  (∀ ω : α, 0 ≤ P ω) ∧ ∑ ω : α, P ω = 1

noncomputable def shannonEntropy {α : Type*} [Fintype α] (P : α → ℝ) : ℝ :=
  ∑ ω : α, entropyTerm (P ω)

noncomputable def mutualInfo {γ δ : Type*} [Fintype γ] [Fintype δ] (W : γ × δ → ℝ) : ℝ :=
  shannonEntropy (fun c : γ => ∑ d : δ, W (c, d)) +
    shannonEntropy (fun d : δ => ∑ c : γ, W (c, d)) -
    shannonEntropy W

noncomputable def condMutualInfo {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    (T : α × β × γ → ℝ) : ℝ :=
  shannonEntropy (fun ac : α × γ => ∑ b : β, T (ac.1, b, ac.2)) +
    shannonEntropy (fun bc : β × γ => ∑ a : α, T (a, bc.1, bc.2)) -
    shannonEntropy T -
    shannonEntropy (fun c : γ => ∑ ab : α × β, T (ab.1, ab.2, c))

def HasBaseMarginal {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
    (Q : α × β → ℝ) (P : α × β × γ × δ → ℝ) : Prop :=
  ∀ ab : α × β, ∑ cd : γ × δ, P (ab.1, ab.2, cd.1, cd.2) = Q ab

noncomputable def ingletonTriple {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
    (P : α × β × γ × δ → ℝ) : ℝ × ℝ × ℝ :=
  (condMutualInfo (fun abc : α × β × γ => ∑ d : δ, P (abc.1, abc.2.1, abc.2.2, d)),
   condMutualInfo (fun abd : α × β × δ => ∑ c : γ, P (abd.1, abd.2.1, c, abd.2.2)),
   mutualInfo (fun cd : γ × δ => ∑ ab : α × β, P (ab.1, ab.2, cd.1, cd.2)))

def ingletonRegion {α β : Type} [Fintype α] [Fintype β] (Q : α × β → ℝ) : Set (ℝ × ℝ × ℝ) :=
  {t : ℝ × ℝ × ℝ |
    ∃ (γ δ : Type) (_ : Fintype γ) (_ : Fintype δ) (P : α × β × γ × δ → ℝ),
      IsJointPMF P ∧ HasBaseMarginal Q P ∧ ingletonTriple P = t}

def scaleTriple (s : ℝ) (t : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (s * t.1, s * t.2.1, s * t.2.2)

def iidPairPMF {α β : Type*} (Q : α × β → ℝ) (n : ℕ) : (Fin n → α) × (Fin n → β) → ℝ :=
  fun ab => ∏ i : Fin n, Q (ab.1 i, ab.2 i)

def stabilizedIngletonRegion {α β : Type} [Fintype α] [Fintype β]
    (Q : α × β → ℝ) : Set (ℝ × ℝ × ℝ) :=
  closure (⋃ (n : ℕ) (_ : 1 ≤ n),
    (fun t : ℝ × ℝ × ℝ => ((n : ℝ)⁻¹ * t.1, (n : ℝ)⁻¹ * t.2.1, (n : ℝ)⁻¹ * t.2.2)) ''
      ingletonRegion (iidPairPMF Q n))

noncomputable def lowerEnvelope {α β : Type} [Fintype α] [Fintype β]
    (Q : α × β → ℝ) (x y : ℝ) : ℝ :=
  sInf {z : ℝ | (x, y, z) ∈ ingletonRegion Q}

noncomputable def stabilizedLowerEnvelope {α β : Type} [Fintype α] [Fintype β]
    (Q : α × β → ℝ) (x y : ℝ) : ℝ :=
  sInf {z : ℝ | (x, y, z) ∈ stabilizedIngletonRegion Q}

def symErasurePMF (p : ℝ) (ab : Fin 2 × Fin 2) : ℝ :=
  if ab = (0, 0) then 0
  else if ab = (1, 0) then p
  else if ab = (0, 1) then p
  else 1 - 2 * p

noncomputable def symErasureInfo (p : ℝ) : ℝ :=
  2 * binaryEntropy p - binaryEntropy (2 * p) - 2 * p * Real.log 2

noncomputable def halfErasurePMF : Fin 2 × Fin 2 → ℝ :=
  symErasurePMF (1 / 2)

noncomputable def halfCoordMap (t : ℝ) : ℝ :=
  entropyTerm (t - 1 / 2) + entropyTerm (1 / 2) - entropyTerm t

noncomputable def halfCoordInv (x : ℝ) : ℝ :=
  sInf {t : ℝ | t ∈ Set.Icc (1 / 2) 1 ∧ x ≤ halfCoordMap t}

noncomputable def halfFourAtomPMF (α β : ℝ) (ω : Fin 2 × Fin 2 × Fin 2 × Fin 2) : ℝ :=
  if ω = (0, 1, 0, 0) then 3 / 2 - α - β
  else if ω = (0, 1, 0, 1) then α - 1 / 2
  else if ω = (0, 1, 1, 0) then β - 1 / 2
  else if ω = (1, 0, 1, 1) then 1 / 2
  else 0

noncomputable def halfDualFourAtomPMF (α β : ℝ) (ω : Fin 2 × Fin 2 × Fin 2 × Fin 2) : ℝ :=
  if ω = (1, 0, 0, 0) then 3 / 2 - α - β
  else if ω = (1, 0, 0, 1) then α - 1 / 2
  else if ω = (1, 0, 1, 0) then β - 1 / 2
  else if ω = (0, 1, 1, 1) then 1 / 2
  else 0

noncomputable def halfEnvelopeFormula (α β : ℝ) : ℝ :=
  if α * β ≤ 1 / 2 then
    binaryEntropy α + binaryEntropy β -
      (entropyTerm (3 / 2 - α - β) + entropyTerm (α - 1 / 2) +
        entropyTerm (β - 1 / 2) + entropyTerm (1 / 2))
  else 0

noncomputable def halfEnvelopeSurface (x y : ℝ) : ℝ :=
  halfEnvelopeFormula (halfCoordInv y) (halfCoordInv x)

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

def firstMarginal {α β : Type*} [Fintype β] (Q : α × β → ℝ) (a : α) : ℝ :=
  ∑ b : β, Q (a, b)

noncomputable def minPosAtom {α : Type*} (p : α → ℝ) : ℝ :=
  sInf {r : ℝ | ∃ a : α, 0 < p a ∧ p a = r}

def IsMutuallyDeterministic {α β : Type*} (Q : α × β → ℝ) : Prop :=
  (∀ a : α, ∀ b₁ b₂ : β, 0 < Q (a, b₁) → 0 < Q (a, b₂) → b₁ = b₂) ∧
  (∀ b : β, ∀ a₁ a₂ : α, 0 < Q (a₁, b) → 0 < Q (a₂, b) → a₁ = a₂)

section
open Filter Real Set
open Finset hiding Icc Ico Ioc Ioo Ici Ioi mem_univ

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
  sorry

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
  sorry

theorem half_erasure_four_atom_uniqueness {γ δ : Type*} [Fintype γ] [Fintype δ]
    {α β : ℝ} (hα : α ∈ Ioo (1 / 2) 1) (hβ : β ∈ Ioo (1 / 2) 1) (hαβ : α * β < 1 / 2)
    {P : Fin 2 × Fin 2 × γ × δ → ℝ} (hP : IsJointPMF P)
    (hM : HasBaseMarginal halfErasurePMF P) (hred : IsReducedExtension P)
    (htr : ingletonTriple P = (halfCoordMap β, halfCoordMap α, halfEnvelopeFormula α β)) :
    ∃ (eγ : Fin 2 ≃ γ) (eδ : Fin 2 ≃ δ),
      (∀ a b i j, P (a, b, eγ i, eδ j) = halfFourAtomPMF α β (a, b, i, j)) ∨
      (∀ a b i j, P (a, b, eγ i, eδ j) = halfDualFourAtomPMF α β (a, b, i, j)) := by
  sorry

theorem half_erasure_ingleton_region_closed_nonconvex :
    ingletonRegion halfErasurePMF =
      {t : ℝ × ℝ × ℝ |
        t.1 ∈ Icc 0 (Real.log 2) ∧ t.2.1 ∈ Icc 0 (Real.log 2) ∧
          halfEnvelopeSurface t.1 t.2.1 ≤ t.2.2} ∧
    IsClosed (ingletonRegion halfErasurePMF) ∧
    ¬ Convex ℝ (ingletonRegion halfErasurePMF) := by
  sorry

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
  sorry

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
  sorry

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
  sorry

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
  sorry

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
  sorry

end

end Arxiv261204559

end
