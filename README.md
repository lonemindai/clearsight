# Clearsight

This paper covers the certified math behind Clearsight. The real-time renderer itself is not certified.

The live certified loop described here is CAR, as recorded in the November 2026 demo builds; its certificate covers the light solve on its own mesh, not the final picture.

LoneMind AI

**Paper:** [Clearsight.md](Clearsight.md)

The paper describes adaptive radiosity for matte scenes with an error check on the light solve and a defined refusal path. CAR (Certified Adaptive Radiosity) is the solver's technical name.

- The error bound and the Collatz–Wielandt bracket are classical results. The paper claims no new theorem.
- The bound covers the discrete system of each mesh, evaluated in floating point. It does not cover discretisation error.
- Lischinski, Smits and Greenberg (SIGGRAPH 1994) is the closest prior bound work, and it bounds more than this does (§2.4).
- In the recorded planted-defect frames of the 3D builds v1 to v5, every refusal is reported on screen, but the picture is not always blanked (§5.2).

The evidence files identified in Appendix B are not part of this repository.
