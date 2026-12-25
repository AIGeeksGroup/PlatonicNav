# Limitations

This page complements the limitations discussed in the paper.

- **Blind matching.** The paper does not directly measure the cluster-to-category matching accuracy. The performance of blind matching still falls behind that of CLIP, which is trained with cross-modal supervision. We regard it as an initial attempt that points to the possibility of grounding language goals without paired vision-language data.
- **One-to-one assumption.** Blind matching assumes a one-to-one correspondence between visual clusters and language categories. We have not evaluated its robustness to missing or additional categories, mismatched numbers of clusters and categories, or clustering errors. The relational alignment it relies on is an empirical property of the encoders, not a theoretical guarantee.
- **Evaluation setting.** PlatonicNav plans on an offline pre-built map. Due to the limited long-distance capability of the ObjectReact-style controller, the results on HM3D-OVON and R2R-CE are obtained on short-horizon subsets.
- **Scope of R2R-CE.** On R2R-CE, the instruction is used only to extract the goal category. Path constraints, the order of sub-goals, and multiple landmarks are not handled, so the results do not reflect complete instruction following.
- **Real-world experiments.** Only qualitative experiments are conducted on the real-world robot platform.
- **Code release.** The public code is a simplified reference implementation.
