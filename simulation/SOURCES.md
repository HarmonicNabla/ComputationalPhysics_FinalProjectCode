# Sources for `Rebuild/`

| Item | Value | Source | How checked |
|---|---|---|---|
| M30 (NGC 7099) core parameters | 2018 paper: $r_c = 0.06\,\text{pc}$, $\sigma_0 = 5.5\,\text{km/s}$; updated online catalog: $r_c = 0.09\,\text{pc}$, $\sigma_0 = 5.9\,\text{km/s}$, $M = 1.21\times 10^5\,M_\odot$ *(our model's $r_c \approx 0.058\,\text{pc}$ matches the 2018 core scale; its internal speeds are ~1.7× higher than M30's because our 15k-star Plummer cluster is more compact than M30's full $r_h$)* | Baumgardt & Hilker (2018), MNRAS 478, 1520 (`arXiv:1804.08359`) & updated online catalog | Verify primary table values directly before citing in final paper |
| NGC 6535 parameters | $M = 1.98\times 10^4\,M_\odot$, $r_c = 0.20\,\text{pc}$, $\sigma_0 = 4.13\,\text{km/s}$ | Same catalog | Web search summary; confirm directly before citing |
| Collisional blue stragglers in M30 | Double blue-straggler sequence linked to core collapse | Ferraro et al. (2009), *Nature* 462, 1028 | Web search summary; confirm paper text before citing |
| Equal-mass globular cluster merger morphology (ellipticity & rotation) | Target comparison for Stage 2 merged remnant | Baumgardt, Makino, Hut, McMillan & Portegies Zwart (2003), ApJ 589, L25 (`arXiv:astro-ph/0301469`) | Cited for Stage 2; read directly before quoting numbers |
| Plummer equilibrium sampling | $f(E) \propto (-E)^{7/2}$ rejection method | Aarseth, Hénon & Wielen (1974), A&A 37, 183 | Standard textbook construction (verified via virial ratio $2T/|W| = 1$) |
| Gravitational-focusing cross section & collision rate | $\Sigma = \pi d^2 (1 + 2G(M_1+M_2)/(d v^2))$ | Binney & Tremaine (2008), *Galactic Dynamics*, 2nd ed. | Standard two-body conservation derivation |
| Two-level FFT Poisson solver & zero-padding | Isolated $\Phi \to 0$ at $\infty$ vs. periodic $-4\pi G e^{-k^2 s^2}/k^2$ | Hockney & Eastwood (1988); Springel (2005); Class notes Chapters 2, 3, 5, 9 | Verified numerically in `validate.py` against direct sum & exact sinusoid |
| Stellar mass/radius templates | $1.0\,M_\odot / 1.0\,R_\odot$ ($n=3$), $0.5\,M_\odot / 0.37\,R_\odot$ ($n=1.5$) | Lombardi, Rasio & Shapiro (1995), `arXiv:astro-ph/9511074` | Read directly in `../star_collision_v2/SOURCES.md` |
