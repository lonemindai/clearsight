# Clearsight

This paper covers the certified math behind Clearsight. The real-time renderer itself is not certified.

The live certified loop described here is CAR, as recorded in the November 2026 demo builds; its certificate covers the light solve on its own mesh, not the final picture.

LoneMind AI
## 1 Introduction

Interactive global illumination must trade image quality against frame time. A radiosity iterate can look stable while still being far from the solution of the transport system it actually represents. Conversely, a solver may fail to meet its stopping rule, or the form-factor data may fail a physical-consistency gate. A useful live system therefore needs a checkable stop condition and a defined refusal path—not just a plausible image.

We study **Certified Adaptive Radiosity (CAR)**. That is the solver's name; the accurate description is adaptive radiosity with a certified solve (§2.8). It is an engineering loop for matte radiosity: solve a discrete transport system, evaluate an a posteriori error certificate, refine the mesh using geometric and lighting heuristics, and re-certify the new system. If the certificate or the input gate fails, the loop refuses. The rule is to withhold the display; the 2D demo does this. In the recorded planted-defect frames of the 3D builds v1 to v5, the refusal is reported on screen every time, but the picture is blanked only for scaled reflectance in v1 to v3 (§5.2). The central result is deliberately narrow: on the recorded demonstrations, a certified solve loop closed in a live 3D application and refused planted defects; a separate 2D instrument quantifies the solve certificate and adaptive-effort mechanism.

The underlying residual bound is classical: for a contraction with constant $c<1$, the distance to its fixed point is at most residual divided by $1-c$. So are the Collatz–Wielandt bracket and the older radiosity literature on error bounds and adaptive refinement (§2). We claim neither a new theorem nor certificate-driven mesh refinement. In CAR, refinement is heuristic; after each remesh, the discrete solve is checked again. The certificate bounds error to the solution of that mesh, not the error between the mesh and continuous scene.

The evidence has two distinct parts. The 2D experiment reports operation counts, certificate behavior, and a modest per-patch effort saving (§4). The 3D record ties certification counts and timings to individual builds and packages (§5); these rows are not pooled across builds. Neither establishes a general speedup or perceptual-quality guarantee. All certificate arithmetic is evaluated in floating point, not interval arithmetic (§3.6 gives the precisions), and the form-factor gate does not certify geometric accuracy (§6).

The paper's contribution is thus an implementation result with explicit limits: a live solve–check–refine–display loop, per-frame discrete-solve bounds when the gates pass, and refusal when the recorded criteria do not. It is not a claim to certify the continuous image, solve specular transport, or improve on prior bound-driven refinement methods.

## 2 Background and prior art

The label [LIT] marks a cited result; all labels are defined in §3. Page numbers are those of the PDF we read, not journal pagination, unless stated.

This section places CAR against what already exists. In brief: the error bound we use is classical. The idea of letting error bounds drive radiosity refinement is about thirty years old. Our contribution, stated in §1 and evidenced in §4–§5, is narrower: a certified solve loop that runs live, per frame, and refuses when it cannot certify (§5.2 states what the 3D builds v1 to v5 then display in the recorded planted-defect tests).

### 2.1 The bound: Banach fixed point and the Neumann series

Matte radiosity on a mesh is the linear fixed point $B = E + KB$, with $K = \operatorname{diag}(\rho)F \ge 0$ (§3.1). If some norm gives $\|K\| \le c < 1$, then $T(B) = E + KB$ is a contraction. The Banach fixed-point theorem then gives a unique solution $B^\star$ and the a-posteriori estimate
$$\|B^\star - \hat B\| \le \frac{\|T(\hat B) - \hat B\|}{1-c}\quad\text{for any }\hat B,$$
which is equivalent to the Neumann-series bound $\|(I-K)^{-1}\| \le \sum_{k\ge 0} c^k = 1/(1-c)$. This is textbook material, and we claim nothing for it.

- The radiosity literature already uses the Neumann form. Lischinski, Smits and Greenberg 1994 (LSG94, discussed in §2.4) §3.1 (p.2) proves that the lower-bound system converges by writing $(I-\underline K)^{-1} = I + \sum_{i\ge1}\underline K^i$, with Jacobi iteration as the partial sums. §3.2 (p.3) bounds each upper iterate by $E_{\max}(1+\rho_{\max}+\dots+\rho_{\max}^k) < E_{\max}/(1-\rho_{\max})$. That is the a-priori form of the same series [LIT].
- The equivalent statement in Lean's Mathlib is `ContractingWith.dist_fixedPoint_le`. In earlier, unpublished work we derived a per-step stop rule from it and checked that rule in the Lean kernel, for any complete metric space. That check covers the general rule only. This paper makes no claim of a kernel-checked radiosity solve, and the check does not cover the floating-point code (§3.6). The proofs used here are the ones written out in §3.2.

**Borisevich, Prop 4.5.** Borisevich, *Certified Inference and Training for Deep Equilibrium Networks: A Continuation Framework with Polynomial Complexity Guarantees* (arXiv:2609.16485v1), Prop 4.5 (p.8, with the proof running onto p.9), shows that if the full layer map $f$ is $\kappa$-contractive with $0\le\kappa<1$, then every numerical state $\hat x$ satisfies $\|\hat x - x^\ast\| \le \|\hat x - f(\hat x)\|/(1-\kappa)$, in the Euclidean norm. Put $f = T$ and $\kappa = c$, and use the infinity norm in place of the Euclidean norm, and this is our residual certificate (§3.2). Our step certificate follows from it in one line. The paper also has the refusal semantics we use: "a budgeted implementation returns either certified success or inconclusive termination" (abstract of arXiv version 2). So the CAR stop rule is the same bound as Borisevich Prop 4.5, in another norm and applied to a different operator. The certificate is not ours, and neither is the success-or-refuse contract [LIT]. The author reports a Lean 4 verification of the paper's quantitative core. We have not rebuilt it, so we do not cite it as independently kernel-checked.

**Collatz–Wielandt.** The bracket $\min_i (Kx)_i/x_i \le \rho(K) \le \max_i (Kx)_i/x_i$ for $K \ge 0$, $x > 0$ is classical Perron–Frobenius theory. Collatz (1942, journal p. 223) proves that, for a matrix with nonnegative entries and any positive vector, the largest root lies between the smallest and the largest of these quotients. Wielandt (1950, journal p. 643, eq. 4) gives the max–min form for irreducible nonnegative matrices and cites Collatz's inclusion theorem. Our earlier kernel-checked result (for an entrywise nonnegative real matrix $A$: $\rho(A) < 1$ ⇔ Jacobi settles ⇔ a positive certificate exists, that is, some $v > 0$ with $Av < v$) is an equivalence assembled from these classical facts. It is an independent re-proof, in Lean, of a classical result in the line of Perron, Frobenius, Collatz, Wielandt and Fiedler–Pták, in print since 1962, and not a new theorem.

### 2.2 Adaptive and progressive radiosity: Cohen et al.

On LSG94's account, adaptive subdivision driven by an error estimate goes back to Cohen et al. 1986: LSG94 §2 (p.2) calls Cohen's adaptive subdivision algorithm "the first attempt at a posteriori error estimation": elements are split when their radiosity differs from their neighbours' by more than a threshold, a heuristic that "may fail to identify elements that should be subdivided". Progressive refinement is the subject of Cohen, Chen, Wallace and Greenberg (SIGGRAPH '88, pp. 75–84).

- We could not obtain the 1986 paper. We cite it from its publisher record ("An Efficient Radiosity Approach for Realistic Image Synthesis", IEEE CG&A 6(3), 26–35) and describe it only through LSG94. Bibliographies disagree about it: LSG94 ref. [8] gives issue 6(2), and CF90 lists 6(3) under the title "A Radiosity Solution for Complex Environments".
- CAR's solver adaptivity (the per-patch residual push, §3.4) is a Southwell-type relaxation in the progressive-refinement family. In ours the patch picked is the one with the largest residual entry, and stopping is decided by the certificate rather than by a convergence heuristic. Cohen et al. 1988 (p.4) already shoot from the patch whose unshot radiant energy is greatest. Our selection rule is therefore theirs up to the area weighting; what differs is the stopping test.

**Campbell & Fussell 1990** (CF90), from the same lineage of adaptive meshing, generates an initial mesh along shadow boundaries and then refines "using both further shadow boundary subdivision and intensity-gradient refinement" (p.2). The refinement is triggered by "measuring the intensity gradient between neighboring vertices in the mesh" (p.3), and element form factors are estimated from the emitter centroid (p.5). These criteria are heuristics, and the paper offers no bound.

### 2.3 Discontinuity meshing: Lischinski–Tampieri–Greenberg

- **LTG92** (read in the Cornell technical-report version of IEEE CG&A 12(6) 1992). D0 discontinuities "are introduced by edges or vertices of occluders (or the light source itself) lying on the receiver" (p.6). They are "precomputed before the iterative solution begins" (p.11) and inserted as mesh boundaries.
- **LTG93** (SIGGRAPH '93). This paper combines hierarchical radiosity with discontinuity meshing. It defines per-link $F^{\min}_{rs} = \inf_{x\in r}F_{xs}$ and $F^{\max}_{rs} = \sup_{x\in r}F_{xs}$, and bounds the transfer error by $\rho_r(B^{\max}_sF^{\max}_{rs}V^{\max}_{rs} - B^{\min}_sF^{\min}_{rs}V^{\min}_{rs})$ (p.3, eqs. 1–2). It gives no conservative method for computing $F^{\min}, F^{\max}$.

What we use from this line: in our separate 2D field-bound instrument (§2.4), source edges must be mesh vertices, or the field bound stays valid but never shrinks. That is discontinuity meshing used as a precondition of a bound. It is LTG's idea, and we claim nothing for it.

### 2.4 Lischinski–Smits–Greenberg 1994: the closest prior bound work

LSG94, "Bounds and Error Estimates for Radiosity", SIGGRAPH '94 (read in an archived copy of the ACM PDF; its hash is in Appendix B), is the nearest prior work, and we place CAR against it carefully.

**What LSG94 bounds.**
1. *The exact continuous radiosity function, not only the discrete solve.* Section 3 computes "two piecewise constant functions that are guaranteed to bound the exact solution B(x) from below and from above", with $\underline B_i \le B(x) \le \bar B_i$ for all $x \in S_i$ (p.2). These bounds "pertain to both B(x) and $\hat B(x)$", which gives "a conservative upper bound on the error $\|B(x)-\hat B(x)\|$" (p.2). This target includes discretisation error.
2. *Method: coefficient bracketing.* Bracketing replaces "the coefficients of the discrete linear system (2) by infima and suprema bounding the corresponding continuous functions over the areas of the elements" (§3, p.2). The lower system $(I-\underline K)\underline B = \underline E$ is solved by Jacobi (§3.1). The upper system needs a sorted, row-truncated iteration, because $I - \bar K$ need not be diagonally dominant and "it is possible for $I-\bar K$ to be singular" (§3.2, p.3, eq. 3).
3. *Error propagation through interreflection is included.* The bounds "account for the propagation of errors due to interreflections" (abstract, p.1).
4. *Local norms.* From the brackets, §4 (p.5, eqs. 4–6) derives $L^\infty$, $L^1$ and $L^2$ local error bounds. §4.1 adds a cheaper non-conservative variant: a single gather from $\hat B$ that does not account for propagation.
5. *Refinement driven by the bounds.* §5 (pp.6–7, eq. 9) relates link errors $\Delta K_{ij}\bar B_j$, weighted by lower-bound importance, to $\|\bar B - \underline B\|_1$. It refines the links with the largest effect on the total bound. This is error-bound-driven refinement, the closed loop, in 1994.

**Where LSG94's guarantee is conditional.** Everything rests on the form-factor bounds $\underline F_{ij}, \bar F_{ij}$. §3.4 (p.4) says: "We know of no analytical way of computing such bounds". The implementation evaluates the point-to-polygon form factor "at the center and at the vertices of each receiving patch", and "these bounds are not conservative". HS98 (p.3) reads LSG94 the same way: they "still resorted to sampling". So LSG94's *algorithm* is conservative given conservative $F$ bounds, but its *implementation* is not.

**How CAR differs.** The differences are in scope and in mechanism, and on scope CAR is weaker.

| | LSG94 | CAR (this paper's solver) |
|---|---|---|
| Quantity bounded | exact continuous $B(x)$, so discretisation is included (p.2) | the solve of *this mesh's* discrete system, $\|B_N - B_k\|_\infty$; discretisation **not** included (§3.6) |
| Mechanism | bracket coefficients with inf/sup, then solve two bracketing systems (§3.1–3.2) | one contraction constant $c$ (or a CW weight), plus a residual or step certificate on the live iterate (§3.1–3.3) |
| Conditional on | form-factor bounds, which are sampled and non-conservative in their implementation (§3.4, p.4) | floating-point evaluation of $c$ and of the residual, not interval arithmetic (§3.6); otherwise unconditional for the discrete system as solved (from v3, with the rescaled rows of §3.3) |
| Refinement | links ranked by their effect on the total bound via importance (§5) | solver effort by largest residual entry (§3.4); mesh refinement in the 3D demo is heuristic (§3.4) |
| Setting | offline hierarchical radiosity; plots across one floor line (§3.5, §4.2) | per-frame live loop (§4–§5); in the recorded planted-defect frames of v1 to v5 every refusal is reported, but the picture is not always blanked (§5.2) |
| Refusal when $\rho \ge 1$ | not discussed: §3.1 takes reflectances below 1, which makes the lower system strictly diagonally dominant, and §3.2 truncates the rows of the upper system | CW lower bound $>1$ ⇒ REFUSE (§3.3; the 3D solvers whose source we read trigger on $c \ge 1$ instead, which covers this case) |

In short, LSG94 bounds more than we do (the field, not just the solve), in the same closed-loop architecture. Its rigour depends on an unsolved form-factor bounding step. Ours bounds less, but the residual that remains is a floating-point evaluation question. LSG94 also brackets the solve, though by a different construction: two bracketing systems rather than one contraction estimate on one iterate. We do not claim that the residual form is an improvement on bracketing. It is a different, cheaper object with a narrower meaning.

**Our own field-error work is separate.** An η bound on $\|B_{\text{field}} - B_k\|_\infty$ that does include discretisation, for 2D convex rooms, exists as a separate, unpublished instrument. An occluded variant uses an LSG-inspired visibility classification. LSG94 itself has no such classifier. That work is **not** part of the live CAR loop evaluated in this paper and is not claimed here.

### 2.5 Holzschuch–Sillion 1995/1998

- **HS95** (EGWR '95) computes the point-wise radiosity gradient in closed form and uses it as a refinement heuristic. The authors note that "none of these refinement criterion are foolproof" (p.7). It has no patch bound.
- **HS98** (CGF 17(4) 197–218, read in the HAL copy). The abstract claims "the first exhaustive algorithm to compute fully reliable upper and lower bounds on the energy being exchanged in each interaction", by "computing first and second derivatives of the radiosity function where appropriate, and making use of two concavity conjectures" (p.2). The conjectures are C1 and C2 (§3.2.2, p.6), and "Despite their apparent simplicity, these conjectures have yet escaped demonstration" (p.6). The bounds drive hierarchical refinement. HS98 is therefore a closed bound-driven refinement loop whose per-link rigour is conjecture-conditional. Its §4.3.3 "Dealing with Singularities" is an empty heading in the HAL copy (p.11, confirmed on the page image).
- **Holzschuch thesis 1996** (ch. 7). The same scheme as HS98, with an explicit trivial fallback: "le facteur de forme ponctuel est majoré par 1, soit calculer une majoration géométrique" (PDF p.108; thesis pagination p.105).

**Relation to CAR.** HS98, like LSG94, bounds per-interaction transfers, which are discretisation-level quantities. CAR does not bound transfers. The overlap is architectural (bounds drive refinement), and HS98 has priority on that.

### 2.6 Stark 2000 and the point-to-polygon kernel

Stark, *Vertex-Based Formulations of Irradiance from Polygonal Sources*, Univ. Utah TR UUCS-00-012, rewrites Lambert's edge sum as "summations on the vertices of the source polygon rather than the edges" (abstract, p.1). "The terms telescope for adjacent non-vertical edges" (§5.1, p.16), and edges lying in the receiver plane are handled exactly (§6.3 "Edges at Infinity", p.18). Stark bounds only the error of clipping in the image plane (§2.3, p.6), point-wise, and gives no bound over a receiver patch.

**Relation to CAR.** Stark matters to the kernel-bound work behind the field η, where it narrows our 3D kernel lemmas in his favour. It does not bear on the solve certificate of this paper. We cite it so the reader does not mistake the live loop for a kernel-bounding contribution.

### 2.7 Other related work

- **Arvo.** Arvo's 1995 thesis, §7.3 "Error Bounds" (thesis p. 173), bounds in operator norm the errors caused by perturbed reflectance and emission (§7.3.1, pp. 174–175), and states that "relating changes in geometry to bounds on the perturbation of G is an open problem" (p. 176). Arvo, Torrance and Smits (SIGGRAPH '94), LSG94's ref. [3], "A Framework for the Analysis of Error in Global Illumination Algorithms", makes the same remark (p.7). It separates error into boundary data, discretisation and computation and derives bounds for each.
- **Hierarchical radiosity** (Hanrahan, Salzman and Aupperle 1991, HSA91). HSA91 records an interaction when the form-factor estimate falls below a threshold and otherwise subdivides the patch with the larger form factor. From v2 the 3D demo also refines links, while $F > \varepsilon$ ($\varepsilon = 0.004$ in v2), but in the solver sources we read that refine links (v3, v6e and the later build of §6, item 6) only the emitting patch is split; the receiver is always a leaf of the mesh.
- **Not surveyed.** Real-time and game GI since 2010 (probe GI, ReSTIR, neural radiance caches) was not searched for certified variants. There was no patent search. Campbell's 1991 thesis, the Sparrow/Howell view-factor material and the BEM singular-quadrature literature could not be accessed and are not surveyed.

### 2.8 What remains for this paper

Given 2.1–2.7, nothing in the bound, the bracket or the refinement architecture is ours. The claim we carry is engineering:

> the certified loop (solve, certify, refine, display) closed live, with a per-frame bound on the solve of the discrete system, rigorous up to floating-point evaluation (§3.6), and an honest refusal when the Collatz–Wielandt bracket proves $\rho \ge 1$ (in the 3D solvers whose source we read, v1, v3, v6e and the later build of §6, item 6, the trigger is $c \ge 1$, which covers that case; §3.3); each part claimed only as far as its evidence in §4–§5 supports.

We therefore describe this work as "adaptive radiosity with a certified solve". The full name, Certified Adaptive Radiosity, would be fair, scoped to the stated error bound and the stated scene class, only once a field bound with a rigorous η drives the mesh. That has not been built into the live loop, so this paper uses the full name, and CAR, only as the solver's technical name; the first form is the accurate description throughout.

The word "Adaptive" in the solver's name is earned only for solver effort and for heuristic meshing. Until a field bound drives the mesh, "adaptive radiosity with a certified solve" is the accurate description (see §3.4).

## 3 Method

Labels: **[CERTIFIED]** = a proven bound, checked on the run; **[MEASURED]** = an observed number, read from a run's recorded output, or in §5 from the evidence pack that transcribes it; **[LIT]** = cited (§2). The 2D reference implementation and its recorded output are unpublished; Appendix B gives their hashes.

### 3.1 The fixed point and the contraction constant

**Model.** A scene is meshed into $N$ matte (Lambertian) patches with reflectance $\rho_i \ge 0$, emission $E_i \ge 0$ and form factors $F_{ij} \ge 0$. Radiosity solves
$$B = E + KB,\qquad K = \operatorname{diag}(\rho)\,F \ \ (K \ge 0 \text{ entrywise}). \tag{3.1}$$
Write $T(B) = E + KB$, and let $B_N$ denote the exact solution of (3.1) on this mesh. In the 2D demo, $F$ comes from crossed strings on a flatland room. In the 3D demo it comes from point-to-patch form factors, held as a dense matrix in v1 and on hierarchical links from v2.

**Contraction constant.**
$$c := \|K\|_\infty = \max_i \rho_i \sum_j F_{ij}. \tag{3.2}$$
For any $u, v$, $\|T(u) - T(v)\|_\infty = \|K(u-v)\|_\infty \le c\,\|u - v\|_\infty$. So when $c < 1$, $T$ is a contraction on $(\mathbb R^N, \|\cdot\|_\infty)$, and $B_N$ exists, is unique, and is the limit of Jacobi iteration $B_{k+1} = T(B_k)$ from any start (Banach [LIT, §2.1]). $c$ is computed from the scene before any iteration: one pass over the rows of $K$.

- **Status.** That $c$ bounds the contraction is a theorem. That the *number* computed equals $\|K\|_\infty$ is a floating-point claim. The 2D demo sums the rows in float64 and adds a margin of $10^{-9}$. This is not interval arithmetic (§3.6).
- **Why $c$ rather than $\rho(K)$.** $\rho(K) \le c$ always, and $c$ can be far looser. In the 2D demo scene, $c = 0.970$ against a measured $\rho = 0.649$ [MEASURED], because one near-white strip sets the maximum row. $c$ is what we can prove cheaply. §3.3 handles the case where it is too loose.

### 3.2 Stop certificates

**Proposition 1 (residual certificate).** If $\|K\|_\infty \le c < 1$, then for **any** $\hat B \in \mathbb R^N$,
$$\|B_N - \hat B\|_\infty \;\le\; \eta_{\text{res}}(\hat B) := \frac{\|E + K\hat B - \hat B\|_\infty}{1-c}. \tag{3.3}$$

**Proposition 2 (step certificate).** If $B_k = T(B_{k-1})$, then
$$\|B_N - B_k\|_\infty \;\le\; \eta_{\text{step}}(k) := \frac{c}{1-c}\,\|B_k - B_{k-1}\|_\infty. \tag{3.4}$$

**Proposition 3 (a-priori count).** From $B_0 = 0$, $\|B_N - B_k\|_\infty \le c^k \|E\|_\infty/(1-c)$.

*Proof.*
- (3.3): Let $r = E + K\hat B - \hat B$. Since $B_N = E + KB_N$, subtracting gives $(I - K)(B_N - \hat B) = r$. Because $\|K\|_\infty < 1$, the Neumann series $\sum_{m\ge0}K^m$ converges in norm to $(I-K)^{-1}$, with $\|(I-K)^{-1}\|_\infty \le \sum_m c^m = 1/(1-c)$. Hence $\|B_N - \hat B\|_\infty \le \|r\|_\infty/(1-c)$.
- (3.4): Apply (3.3) with $\hat B = B_k$. Its residual is $E + KB_k - B_k = E + KB_k - (E + KB_{k-1}) = K(B_k - B_{k-1})$, whose norm is at most $c\,\|B_k - B_{k-1}\|_\infty$.
- Prop. 3: $B_N - B_k = K^k(B_N - B_0) = K^kB_N$, and $\|B_N\|_\infty \le \|E\|_\infty/(1-c)$ by (3.3) with $\hat B = 0$. $\square$

(3.3) is the bound of Borisevich Prop 4.5 with $f = T$, $\kappa = c$ and the infinity norm in place of the Euclidean norm [LIT, §2.1]. It is also Mathlib's `ContractingWith.dist_fixedPoint_le`. Nothing in the proof is ours.

**Stop rule.** Iterate until $\eta \le \tau$, then display $B_k$ with the label "solve error $\le \tau$" [CERTIFIED for the discrete system]. The 2D demo uses (3.4) for Jacobi and (3.3) for the push solver. The 3D demo uses (3.4) with a tolerance relative to the brightest patch, $\eta \le 10^{-3}\max B$ in each colour. The build record gives the same rule and the same tolerance for v1 to v3. The solver sources of v1 and v3 contain the rule but take the tolerance as an argument, so the value $10^{-3}$ rests on the build record. We did not find the v2 source.

**Practical point.** (3.3) holds for any $\hat B$, whatever produced it: a warm start from the previous frame, an untrusted accelerator, a push solver, a GPU iterate. That is what lets the certificate close a live loop. The solver may be anything; the check is one residual evaluation, $O(\text{nnz}(K))$. This "verify any guess" use is a direct corollary of Prop 4.5 [LIT].

**Float floor.** The theorem is stated in exact arithmetic. Once true error reaches float64 rounding, the computed $\eta$ can sit below the computed error. In the demo this happens at true error $\le 8.9\times10^{-16}$ [MEASURED, 10 iterations]. We fix a floor ($10^{-13}$) in advance, test the bound only above it, and report the raw count next to it. $\tau$ must sit well above the floor for the label to mean anything.

### 3.3 When $c \ge 1$: the Collatz–Wielandt bracket

$c \ge 1$ does not mean that no steady state exists. It means that this norm cannot prove one. For $K \ge 0$ and any $x > 0$, set
$$m(x) = \min_i \frac{(Kx)_i}{x_i},\qquad M(x) = \max_i \frac{(Kx)_i}{x_i}.$$

**Proposition 4 (CW bracket) [LIT].** $m(x) \le \rho(K) \le M(x)$.

*Proof.*
- Upper: $Kx \le M x$ means the weighted norm $\|v\|_x := \max_i |v_i|/x_i$ has induced norm $\|K\|_x = \max_i (Kx)_i/x_i = M$ (because $K \ge 0$). So $\rho(K) \le \|K\|_x = M$.
- Lower: $Kx \ge mx$ with $K \ge 0$ gives $K^kx \ge m^kx$, so $\|K^k\|_x \ge m^k$, and by Gelfand $\rho(K) = \lim\|K^k\|_x^{1/k} \ge m$. $\square$

The 2D demo takes $x$ from normalised power steps starting at $x = \mathbb 1$. The 3D demo uses 30 power steps. The bracket is valid at every step. Only its width depends on the step count and on the gap $|\lambda_2|/\rho$.

**Decision rule:**
1. **CERTIFY** if $c < 1$. Use §3.2 in $\|\cdot\|_\infty$.
2. **CERTIFY IN A WEIGHTED NORM** if $c \ge 1$ but $M(x) < 1$. Here $T$ is a contraction in $\|\cdot\|_x$ with constant $c_x = M(x)$. Propositions 1–3 hold verbatim in that norm, and $\|v\|_\infty \le (\max_i x_i)\|v\|_x$ converts the result back.
3. **REFUSE (proved)** if $m(x) > 1$. Then $\rho(K) > 1$, and every induced norm of $K$ exceeds 1, so no contraction certificate of this kind exists in any norm. The Neumann series diverges, and the rule is to withhold the display, with no clamping and no fallback image. The 2D demo follows this rule. In the recorded frames with red reflectance scaled by 2.5, the 3D builds v1 to v5 all report the refusal; v1 to v3 blank the picture, and v4 and v5 do not (§5.2).
4. **REFUSE (undecided)** if neither test fires within the step budget (400 in the 2D demo). This refusal is conservative: no certificate was found, but none was disproved.

**Scope of each outcome.**
- Rule 3 proves $\rho \ge m > 1$. "No physical steady state" needs more: a nonnegative solution of (3.1) fails to exist only if $E$ reaches the part of the scene where $\rho \ge 1$ (for irreducible $K$, a positive left Perron vector $w$ gives $w^\top E = (1-\rho)\,w^\top B \le 0$, a contradiction for $E \ge 0$, $E \ne 0$, $B \ge 0$). Any statement that "no physical steady state exists" should carry that condition.
- **Rule 2 is specified, not exercised.** In the 2D demo the control case (floor reflectance 1.6, $c = 1.600$, CW upper bound $0.936$) is reported "certifiable in a weighted norm; not run here" [MEASURED]. No weighted-norm solve was run. The 3D builds whose solver source we read (v1, v3, v6e and the later build of §6, item 6) do not implement rule 2: their certified stop tests $c < 1$, not the Collatz–Wielandt bracket, which is reported but certifies nothing by itself. Under that stop they refuse whenever $c \ge 1$. That covers every case in which the bracket proves $\rho \ge 1$, because $\rho(K) \le c$, but it does not separate a proved refusal from an undecided one. (v6e and the later build also have two stops that never certify, a step-size test and a fixed bounce count.)
- The 2D demo's proved refusal: all reflectances ×1.8, $c = 1.395$, $m = 1.031$ after 3 CW steps [MEASURED + CERTIFIED as a lower bound]. Measured $\rho = 1.101$.

**A second gate the certificate cannot replace.** Propositions 1–4 certify convergence of (3.1) as given. They do not certify that $F$ is physical. For any row-stochastic $F$, $\rho(\operatorname{diag}(\rho)F) \le \max\rho_i$, so non-reciprocal (second-law-violating) form factors pass. The 3D demo therefore adds a separate operator gate: reciprocity in v1, and enclosure $\max_i\sum_jF_{ij} \le 1$ from v2. In v2 enclosure has a +1% allowance. From v3 the build record drops that allowance; the later sources we read (v3, v6e and the build of §6, item 6) keep a tolerance of $10^{-6}$, and we did not read those of v4 and v5. From v3, too, any row whose sum exceeds 1 is rescaled to 1 before the solve and the gate. What is certified is then the system with the rescaled rows, and such a row is corrected, not refused. This gate is a data check, not part of the contraction proof. Its tolerance is a choice, not a theorem.

### 3.4 Certified-gap-driven effort: per-patch residual push

Proposition 1 holds for any iterate, so the solver can spend work where the certificate is weakest. The push solver keeps $B$ and the residual $r = E + KB - B$:
$$j = \arg\max_i |r_i|;\quad B_j \mathrel{+}= r_j;\quad r \leftarrow r - r_je_j + r_j\,Ke_j,$$
at $2N$ multiply-adds per push. It stops when $\|r\|_\infty/(1-c) \le \tau$. This is Southwell relaxation, the same family as progressive refinement (§2.2) and, on graphs, the local push of Andersen, Chung and Lang [LIT]. The selection criterion is the per-patch term of the certificate itself.

- **Closing recompute.** The maintained $r$ drifts from the true residual in floating point. The certificate is therefore issued on a **recomputed** residual $E + KB - B$ at the stop ($7.8\times10^{-7} \le \tau$) [CERTIFIED].
- **What this is and is not.** It is *adaptive effort on a fixed mesh*. It is not mesh refinement. In the 2D demo the strip that sets $c$ (9.7% of patches) received 17.8% of pushes, and total work was 9% below the certified Jacobi stop [MEASURED]. That is a modest result on one scene.
- **Mesh refinement in the 3D demo is not certificate-driven.** Regions refine by light contrast and, from v3, tiles also refine by distance from the light; in v5 a node splits while its edge is larger than one eighth of its distance from the bulb. From v2, links refine while $F > \varepsilon$. These are heuristics, re-certified after every re-mesh. That is sound: the certificate is per matrix, so a re-mesh is a new (3.1) with a new $c$. But it is not "refinement driven by certified gaps". The field bound that *would* drive the mesh exists only as a separate 2D instrument (§2.4). The solver sources we read (v1, v3, v6e and the later build of §6, item 6) contain no split rule driven by the residual or by η; we did not read those of v2, v4 and v5.

### 3.5 The price quoted in advance

Before iterating, Proposition 3 gives the Jacobi count that guarantees $\tau$:
$$k(c,\tau) = \left\lceil \frac{\log\!\big(\tau(1-c)/\|E\|_\infty\big)}{\log c} \right\rceil \qquad (B_0 = 0,\ 0<c<1). \tag{3.5}$$
The 2D demo computes this count before it iterates [CERTIFIED as an upper bound on the certified stop, in exact arithmetic]. It grows like $\frac{1}{1-c}\log\frac{\|E\|}{\tau(1-c)}$ as $c \to 1$. It is a ceiling set by the worst row, so it is loose whenever $\rho(K) \ll c$. In the demo it held in 8 of 8 cases, with quoted/measured ratios from 1.6 ($c = 0.5$: 21 vs 13) to 57 ($c = 0.995$: 3814 vs 67) [MEASURED]. The same formula prices the a-priori fixed solve in §4's comparison (569 iterations at $c = 0.970$).

Two routes tighten the quote. Both are known, and neither is used in the live loop:
- a CW weight $x$ with $M(x) < c$ replaces $c$ by $M(x)$ in (3.5);
- reciprocity makes $K$ similar to a symmetric matrix, so Chebyshev acceleration gives $O(1/\sqrt{1-c})$ counts (114 against 1128 at $c = 0.99$; these are a-priori counts from separate, unpublished work in another setup, not comparable with the table in §4.2).

The brightness factor $1/(1-\rho)$ is physics and does not go away.

### 3.6 What each certificate covers, and what it does not

1. **Discrete system only.** Every [CERTIFIED] statement in §3.2–§3.5 bounds $\|B_N - B_k\|$, the distance from the iterate to the exact solution of *this mesh's* matrix as the solver uses it (from v3, after the row rescaling of §3.3). It says nothing about $\|B_{\text{field}} - B_N\|$, the discretisation error. The certified solve and the certified picture are different objects. A bound on the picture must also shrink under refinement to be useful, and none is shipped in the live loop.
2. **Floating point, not intervals.** $c$, $M(x)$, $m(x)$, the residual and the step norm are evaluated in floating point. The 2D instrument uses float64 throughout. The 3D solver stores $F$, $B$ and $E$ in float32, and forms the product $KB$ and the difference between successive iterates in float32. The step norm therefore carries float32 rounding, and the relation $B_k = T(B_{k-1})$ that Proposition 2 uses holds only to float32 there; the row sums and the bound itself are formed in float64 (read in the sources of v1, v3, v6e and the later build of §6, item 6). The margin added to $c$ in the 2D demo is a heuristic cover for row-sum rounding, not a proof. The cheap fix is known: because $\eta_{\text{res}}$ holds for any $\hat B$, only the *evaluation* of $c$ and $r$ needs interval arithmetic, never the solve (done for a separate kernel bound, not for CAR). Until then, "certified" means *certified up to floating-point evaluation of the certificate*.
3. **Model.** Matte, view-independent transport on a given $F$. Physical validity of $F$ is a separate gate (§3.3). Specular and glossy transport are outside the class.
4. **Norm.** $L^\infty$ on patch radiosity, a radiometric bound, not a perceptual one.

## 4 Evidence: the 2D demo

Every number in this section is read from the recorded output of the 2D demo (seed 1, 15.7 s of CPU). The output and the program that produced it are unpublished; Appendix B gives their hashes. Labels as in §3.

**Scene.** A flatland room with 4 walls × 64 patches, so $N = 258$. Form factors come from crossed strings. One near-white floor strip ($\rho = 0.97$) sets the worst row, so $c = 0.970$ (which includes the $10^{-9}$ margin), while the measured spectral radius is $0.649$. Target $\tau = 10^{-6}$. Ground truth $B_N$ is a direct solve with residual $8.9\times10^{-16}$.

### 4.1 Certified stop against the a-priori fixed count
| | certified stop (3.4) | fixed count from (3.5) |
|---|---|---|
| Jacobi iterations | **34** | **569** |
| multiply-adds | 2,263,176 | 37,874,916 |
| guarantee at the stop | $\eta = 8.7\times10^{-7} \le \tau$ | $\le \tau$ by (3.5) |
| true error at the stop | $5.0\times10^{-8}$ | $8.9\times10^{-16}$ |

[MEASURED + CERTIFIED] **Both runs carry the same guarantee ($\le \tau$). The certified stop delivers it with 94.0% fewer iterations**. The fixed count ends with a true error about eight orders of magnitude below that of the certified stop ($8.9\times10^{-16}$ against $5.0\times10^{-8}$). That is the price of quoting from the worst row ($c = 0.970$) when the matrix contracts at about $\rho = 0.65$. Note the wording: the comparison is at equal *guaranteed* error, not equal true error.

**Bound tightness.** Over the 64 logged iterations above the float floor $\eta / \text{true}$ has median 17.4, minimum 16.3 and maximum 348. **0 violations above the floor**. The raw count including the float floor is 10, all at true error $\le 8.9\times10^{-16}$, the regime §3.2 excludes in advance. The bound is safe and typically one to two orders of magnitude loose. That looseness is $c$ against $\rho$, the same gap as above.

### 4.2 The price quoted in advance (Prop. 3)
| $c$ | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 | 0.98 | 0.99 | 0.995 |
|---|---|---|---|---|---|---|---|---|
| quoted $k(c,\tau)$ | 21 | 43 | 70 | 153 | 328 | 878 | 1833 | 3814 |
| certified stop | 13 | 21 | 27 | 38 | 48 | 57 | 62 | 67 |
| true error first $\le\tau$ | 12 | 19 | 25 | 35 | 42 | 47 | 49 | 50 |
| measured $\rho$ | 0.39 | 0.55 | 0.63 | 0.71 | 0.75 | 0.77 | 0.78 | 0.79 |

(Reflectances rescaled to each $c$.) [MEASURED + CERTIFIED] **The quote held 8/8** (the certified stop never exceeded it, and there were 0 violations), **but it is loose**: 1.6× at $c = 0.5$, rising to 57× at $c = 0.995$. The quote grows like $1/(1-c)$. The measured stops grow far more slowly, because $\rho$ saturates near 0.79. The certified stop is within 1-17 iterations of the first iteration whose true error is below $\tau$, so the certificate itself costs little at the stop. It is the *advance quote* that is loose.

### 4.3 Per-patch residual push (§3.4)
Scene variant: base reflectances ×0.3 with a $\rho = 0.97$ floor strip, so $c = 0.970$ again.
- **Work:** 1,408 pushes, 726,528 multiply-adds, against 798,768 for the certified Jacobi stop (12 iterations), so **9.0% less** work.
- **Where the work went:** the strip is 9.7% of patches and took 17.8% of pushes. Strip patches averaged 10.0 pushes against 5.0 elsewhere.
- **Certificate on a recomputed residual:** $7.8\times10^{-7} \le \tau$. True error $3.4\times10^{-8}$; 0 violations [CERTIFIED].

Reading: a modest saving on one scene. It shows the mechanism (the certificate's own per-patch term steers the effort), not a general speed-up.

### 4.4 Refusal (§3.3)
- **Proved refusal.** All reflectances ×1.8: $c = 1.395$. After 3 Collatz–Wielandt steps, $m(x) = 1.031 > 1$, so $\rho(K) > 1$ is **proved** [CERTIFIED as a lower bound]. Measured $\rho = 1.101$. Jacobi iterates grow without bound (max 1.26, 2.01, 15.7 and 110 at $k$ = 10, 20, 40, 60). **No image is rendered.**
- **Control (not refused).** Floor reflectance 1.6 only: $c = 1.600$, but the CW upper bound is $M(x) = 0.936 < 1$ after 4 steps, with measured $\rho = 0.822$. The verdict is "certifiable in a weighted norm; not run here". This shows $c \ge 1$ alone is not grounds for refusal. **Rule 2 was not exercised:** no weighted-norm solve was run (§3.3).

### 4.5 What §4 does not show
- One scene family, one seed, 2D flatland, $N = 258$. No timing claims: these are operation counts.
- No discretisation error. Ground truth is the exact solution of *this* mesh's matrix (§3.6 item 1).
- Float64 evaluation of $c$ and $\eta$, not intervals (§3.6 item 2).
- The live 3D loop is §5's evidence, not this section's.

## 5 Evidence: the 3D demo

Figures below are transcribed from an evidence pack compiled on 2026-11-16 from the build report and the solver sources. Both the pack and the report are unpublished; Appendix B gives their hashes. The one exception is the account of what the screen shows after a refusal (§5.2), which we read from recorded frames. No figure was re-run for this paper. The pack keeps each build's package (pck) and solver DLL identity separate; certified frame counts are not pooled across builds.

### 5.1 Certified frames

The recorded v2 adaptive 6.25 cm run certified **356/356 frames**. Its frame time was 3.33 ms median, 8.56 ms p99, and 9.53 ms maximum [MEASURED].

Later builds are separate records, not extensions of a single aggregate: v3 adaptive 1.56 cm certified 356/356; v4 adaptive certified 356/356; v5 adaptive certified 356/356 (the identity of the v5 solver library is not stated in the report and is therefore unverified). Their measured p99 times were respectively 12.73 ms, 8.33 ms and 7.52 ms [MEASURED]. These are loaded-host observations, not a benchmark comparison.

The certificate is for the discrete solve at each frame; it does not cover discretisation error. The recorded 3D stop rule is $c/(1-c)\,\|\Delta B\| \le 10^{-3}\max B$; the records describe 30 power steps for the Collatz–Wielandt bracket. Refinement is heuristic and each remesh is re-certified, not chosen by the certificate (§3.4).

### 5.2 Refusal controls and scope

The record includes planted defects: red reflectance scaled by 2.5 produced a lower spectral-radius bound at least 1.72 and was refused; non-reciprocal form factors with row sums 1.52–1.60 were refused by the enclosure gate. The same non-reciprocal data in approximate, uncertified mode was silently accepted, illustrating why the gate matters [MEASURED]. These are recorded controls, not evidence that every invalid input is detected. From v3 the form-factor defect was planted after the row rescaling of §3.3, so it shows that the gate catches bad data reaching it, not that a row above 1 in an ordinary mesh would be refused.

A refusal in the 3D builds is a refusal of the certificate, not always of the picture. We read this from ten recorded defect frames, two for each of v1 to v5, and not from the evidence pack. The frames are unpublished and are not listed in Appendix B. In all ten the screen reads NOT CERTIFIED. With non-reciprocal form factors all five builds still draw the lit scene. With the red reflectance scaled, v1 to v3 show a black scene, while v4 and v5 still draw a lit scene. So builds v1 to v5 do not meet the strict rule of §3.3, no picture without a certificate; the 2D demo does.

The evidence pack identifies a softened direct-light term: attenuation uses $1/(r^2+0.05)$ and samples are offset 0.02 m along the surface normal. A diagnostic attributes the observed near-light and narrow-cone discrepancy to this softening. The reference tracer shares that law, so the frozen-moment accuracy comparison cannot expose this bias [MEASURED/diagnostic]. In a later build (v7), hardware ray tracing remained blocked by `VK_ERROR_DEVICE_LOST`, and a GPU compute-BVH tracer was reported at 26–34× CPU [MEASURED]. Neither result changes the solver-certificate scope.

### 5.3 Evidence boundary

The pack explicitly marks the claim that honest hierarchical form-factor rows close as low as approximately 0.60 **UNVERIFIED**: the value came from a development self-test and no recorded output of these builds contains it. We therefore do not report it as a measured result for these builds (see §6, item 5). The record gives the upper-side enclosure statistic (v2 max row sum 1.0015), but no verified lower-side closure value. Likewise, the identities of the v5 and v6e solver libraries are absent from the source report. No accuracy claim here is stronger than the comparison in the evidence pack, which covers still frames only.

## 6 Limits

Each limit is stated as a fact about what was built and measured, not as future work.

1. **Matte transport only.** The model is (3.1): Lambertian, view-independent radiosity on a given $F$. Specular and glossy transport fall outside the operator class, so the certificate says nothing about them. A convex mirror ball, treated in separate work, enters only as a one-bounce *source* term. It does not extend the certificate to specular paths.
2. **Cost grows with brightness.** The a-priori count (3.5) grows like $\frac{1}{1-c}\log\frac{\|E\|}{\tau(1-c)}$. The factor $1/(1-\rho)$ is physics: bright, closed scenes need more bounces, whatever the solver. The quote is safe but loose, 1.6× to 57× over the measured certified stop (§4.2). Chebyshev acceleration and a CW-weighted $c$ would tighten it, and neither is in the live loop (§3.5).
3. **Moving geometry pays for form factors.** The certificate is per matrix. Any change of geometry is a new (3.1): new $F$, new $c$, new certificate. The solve can warm-start (Prop. 1 holds for any $\hat B$), but the form-factor recomputation is not amortised. It may dominate the frame cost when geometry moves; the evidence we read does not record its share.
4. **The solve, not the picture.** $\eta$ bounds $\|B_N - B_k\|_\infty$ on the mesh's own matrix as the solver uses it (from v3, after the row rescaling of §3.3). It does not bound the discretisation error $\|B_{\text{field}} - B_N\|$. A field bound that is valid but does not shrink under refinement is useless as a display claim, and no field bound is shipped in the live loop. Mesh refinement in the 3D build is heuristic and re-certified after each re-mesh. It is not driven by the certificate (§3.4).
5. **Form-factor accuracy is outside the proof.** The certificate treats $F$ as given. A separate data gate checks reciprocity (v1) or enclosure, $\max_i\sum_jF_{ij} \le 1$ (from v2; the allowance and the row rescaling are described in §3.3). That gate does not bound how far $F$ is from the true geometric form factors. The enclosure gate tests only the upper side, so it does not catch rows that fall short of 1. A development self-test gave a figure of about 0.60 for the lowest hierarchical rows; no recorded output of the builds in §5.1 contains it, so for them it stays unverified (§5.3). In a closed room the exact sum is 1, so a row at 0.60 would be missing about 40% of its form-factor weight.
6. **A softened direct-light model.** The 3D solver softens the light-to-receiver distance as √(r² + 0.05 m²) and offsets samples 2 cm from surfaces. That softening makes the 1/r² falloff too low at close range. In the later build used for a test with many lamps, the spot-cone test uses the same softened distance: cos θ is scaled by r/√(r²+0.05), so a cone of half-angle θ lights nothing within about 0.22 m / tan θ (5.1 m at 2.5°). The softening is a modelling choice inside $E$, and the offset enters the visibility rays behind both $E$ and $F$, so the certificate sees neither.
7. **Floating point, not intervals.** $c$, $m(x)$, $M(x)$ and the residuals are evaluated in floating point (float64 in 2D; in 3D, float32 light values, matrix products and step differences, with row sums and the bound in float64), with a heuristic $10^{-9}$ margin on $c$ in the 2D demo only. "Certified" therefore means *certified up to floating-point evaluation of the certificate*. The known fix needs interval arithmetic only for evaluating $c$ and $r$, never for the solve (§3.6).
8. **Weighted-norm certification is specified, not exercised.** Rule 2 of §3.3 was identified in the 2D control case but never run (§4.4).
9. **Evidence scale.** The 2D demo is one scene family at one seed, with $N = 258$. The 3D figures (§5) are each tied to their own build. They are not merged, and they are not a benchmark against other GI systems.
10. **A refusal is reported, not always blanked.** In the recorded planted-defect frames of builds v1 to v5, every refused frame is marked NOT CERTIFIED, but seven of the ten still show a lit scene (§5.2).

## 7 Conclusion

The CAR solver demonstrates an engineering pattern for interactive matte radiosity: solve a discrete transport system, check the iterate with an a-posteriori certificate, re-certify after heuristic remeshing, and refuse when the gates fail. The 2D demo then withholds the picture; in the recorded planted-defect frames, the 3D builds v1 to v5 report every refusal but do not always blank the picture. The 2D evidence shows that certificate-based stopping can avoid substantial work relative to a worst-row advance quote, while per-patch residual effort yielded a modest saving on one scene. The 3D evidence records certified frames and planted-defect refusals on identified builds.

The scope is as important as the result. The certificate bounds the discrete solve, not the continuous scene or discretisation error. Its arithmetic is floating point, the physical-consistency gate does not establish form-factor accuracy, and the mesh refinement is not certificate-driven. Thus the evidence supports a live certified-solve loop—not a certified image, a universal speedup, or a new radiosity bound. Extending those claims requires evidence and guarantees beyond the record presented here.

## References

Page numbers in the text refer to the PDF copies we read, unless the text says otherwise. Entries marked † are cited from their publisher record and were not read.

- R. Andersen, F. Chung, K. Lang. Local Graph Partitioning using PageRank Vectors. FOCS 2006, 475–486. doi:10.1109/focs.2006.44 †
- J. Arvo. Analytic Methods for Simulated Light Transport. PhD thesis, Yale University, 1995.
- J. Arvo, K. Torrance, B. Smits. A Framework for the Analysis of Error in Global Illumination Algorithms. SIGGRAPH '94, 75–84. doi:10.1145/192161.192179
- E. Borisevich. Certified Inference and Training for Deep Equilibrium Networks: A Continuation Framework with Polynomial Complexity Guarantees. arXiv:2609.16485, versions 1 and 2.
- A. T. Campbell, D. S. Fussell. Adaptive Mesh Generation for Global Diffuse Illumination. SIGGRAPH '90, Computer Graphics 24(4), 155–164. doi:10.1145/97880.97896
- M. F. Cohen, D. P. Greenberg, D. S. Immel, P. J. Brock. An Efficient Radiosity Approach for Realistic Image Synthesis. IEEE Computer Graphics and Applications 6(3), 26–35, 1986. doi:10.1109/MCG.1986.276629 †
- M. F. Cohen, S. E. Chen, J. R. Wallace, D. P. Greenberg. A Progressive Refinement Approach to Fast Radiosity Image Generation. SIGGRAPH '88, Computer Graphics 22(4), 75–84. doi:10.1145/378456.378487
- L. Collatz. Einschließungssatz für die charakteristischen Zahlen von Matrizen. Mathematische Zeitschrift 48, 221–226, 1942. doi:10.1007/BF01180013
- M. Fiedler, V. Pták. On Matrices with Non-Positive Off-Diagonal Elements and Positive Principal Minors. Czechoslovak Mathematical Journal 12(3), 382–400, 1962. doi:10.21136/cmj.1962.100526 †
- P. Hanrahan, D. Salzman, L. Aupperle. A Rapid Hierarchical Radiosity Algorithm. SIGGRAPH '91, Computer Graphics 25(4), 197–206. doi:10.1145/127719.122740
- N. Holzschuch. Le contrôle de l'erreur dans la méthode de radiosité hiérarchique. PhD thesis, Université Joseph-Fourier, Grenoble, 1996. HAL tel-00004994.
- N. Holzschuch, F. Sillion. Accurate Computation of the Radiosity Gradient for Constant and Linear Emitters. Rendering Techniques '95, 186–195, 1995. doi:10.1007/978-3-7091-9430-0_18
- N. Holzschuch, F. Sillion. An Exhaustive Error-Bounding Algorithm for Hierarchical Radiosity. Computer Graphics Forum 17(4), 197–218, 1998. doi:10.1111/1467-8659.00285
- D. Lischinski, B. Smits, D. P. Greenberg. Bounds and Error Estimates for Radiosity. SIGGRAPH '94, 67–74. doi:10.1145/192161.192176
- D. Lischinski, F. Tampieri, D. P. Greenberg. Discontinuity Meshing for Accurate Radiosity. IEEE Computer Graphics and Applications 12(6), 25–39, 1992. doi:10.1109/38.163622
- D. Lischinski, F. Tampieri, D. P. Greenberg. Combining Hierarchical Radiosity and Discontinuity Meshing. SIGGRAPH '93, 199–208. doi:10.1145/166117.166143
- M. M. Stark. Vertex-Based Formulations of Irradiance from Polygonal Sources. Technical report UUCS-00-012, University of Utah, 2000.
- H. Wielandt. Unzerlegbare, nicht negative Matrizen. Mathematische Zeitschrift 52, 642–648, 1950. doi:10.1007/BF02230720

## Appendices

### Appendix A. Residual certificate

Let $B_N$ solve $B_N=E+KB_N$, and let $\hat B$ be any computed vector. Define the residual $r=E+K\hat B-\hat B$. Subtracting the equations gives $(I-K)(B_N-\hat B)=r$. If $K$ is a contraction in the chosen norm with constant $q<1$, then the Neumann series gives $(I-K)^{-1}=\sum_{j=0}^{\infty}K^j$ and $\|(I-K)^{-1}\|\le\sum_{j=0}^{\infty}q^j=1/(1-q)$. Therefore
$$\|B_N-\hat B\|\le \frac{\|r\|}{1-q}.$$
For the infinity norm, $q=c=\|K\|_\infty$; in a positive weighted infinity norm, $q=M(x)$ when $Kx\le M(x)x$. This is the classical contraction a-posteriori estimate (§2.1), not a new result. The statement assumes exact evaluation; the implementation evaluates the quantities in floating point (§3.6).

### Appendix B. Evidence and provenance

| Evidence | Identity (SHA-256) | Use |
|---|---|---|
| 2D experiment, recorded output | `3dc8ceeb5f277697c2cbcad2ba4447b2965d4b9f43a40a2a919a09f680f6050c` | §4 counts, bounds and measured ratios |
| 2D experiment, program | `66e03be8daa09b34265be58f56b94fd0930242f854b42ef3f7901f4cd25dc2e7` | generator of the output above |
| LSG94, the PDF copy we read | `7e844f16aafb61ac9687278715f30aa7786002d06edb8b48b7264f07548009dd` | §2.4 quotations and page numbers |
| 3D evidence pack | `995d64a45692e5bf4df9a9f2a0c9a96383260c24284fccbde5b7864c71822e81` | §5 build-specific counts, timing, controls and limits |
| 3D primary report | `6675b3cffe481a49d499fe0452e9375d74212fb2ea2d9fd99283c59c26288bd4` | build identities and recorded measurements, as indexed by the pack |
| 3D diagnostic | `8270f66ffc974b9136e9685bccb06873d063401fd93923963f6b80acc9396954` | softened direct-light cause in §5 |
| Hardware ray-tracing blocker | `b7c21f4a395a637d85672ff9e6a0ae72b4fc889317d017cce7dfb51af645897a` | hardware ray-tracing limitation in §5 |
| Build v2, package | `7ff71c994f4e7a55f790fec5bfe4a8b68ab7265cb070d9b61de800cdb66b9bb0` | §5.1 |
| Build v2, solver library | `18d47043bd2e0089df305e17f2d3fded860ceca389bd6cd3dd5a01d93079afb6` | §5.1 |
| Build v3, package | `cfa3961d5d9ed4c763a7beb0c9fad59bdd6dabd521ba1d036503708ea66ed5bd` | §5.1 |
| Build v3, solver library | `eabe0aabc695395b3a1c8652acddbc596a6c1defbcb48365d25cee23cc498650` | §5.1 |
| Build v4, package | `45a0496b7b6465ddf2ad908ccefa89391cc0d79d9081d4f15e8254f6e7eb7968` | §5.1 |
| Build v4, solver library | `4e6042d3078aac9e978f6a681a3ba24c553091926c791603d6c672ad28a9ec06` | §5.1 |
| Build v5, package | `120df6819aad983d515b60518f4047dc123377cbe901c1419859862866dfe2d7` | §5.1; solver library identity unverified |

The files named in this table are unpublished, except the LSG94 paper; the hashes identify them. Figures must not be merged across builds. The evidence pack states that its figures were transcribed, not independently rerun.
