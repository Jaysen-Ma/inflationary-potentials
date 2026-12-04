<div align="center">
<h1>New Inflationary Potentials with Evolutionary Algorithms</h1>
<p>Chun Hin Ma</p>

<a href="manuscript/study.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red" alt="Read the paper (PDF)"></a>
<a href="results/esr-ranking.csv"><img src="https://img.shields.io/badge/ESR-Candidate%20ranking-blue" alt="Explore the ranked candidate expressions"></a>

</div>

## Overview

Can the shape of one viable inflationary potential suggest another? We start with a family selected from computer-generated expressions,

$$
V(\phi) = c_1 \arctan\!\big[c_2 \sin(c_3\phi)\big].
$$

The arctangent flattens the peaks of the sine curve, creating regions where the inflaton could roll slowly. Following Abel and collaborators, we use a genetic algorithm to search for coefficients that sustain inflation long enough and satisfy the adopted criteria, including a maximum tensor-to-scalar ratio of $r_{\max}=0.061$. The broad search finds **1,641** viable coefficient triples and a narrower search finds **3,596**. [Abel et al., Cosmic Inflation and Genetic Algorithms](https://doi.org/10.1002/prop.202200161)

A direct scan at fixed amplitude resolves **two bands** of viable solutions. Following the field between them helps explain the gap. At point 3 in the figure, the potential still has a flat hilltop, but the first connected slow-roll interval ends on the slope after just **0.21 e-folds**. At point 4 the interval extends across enough of the upper plateau for inflation to reach the pivot scale.

![Broad arctan–sine search region and two viable bands at fixed amplitude, with five numbered coefficient pairs](docs/figures/viable-regions.png)

On the left, colour gives the median $\log_{10} c_1$ among viable amplitudes at each pair of shape coefficients. On the right, green marks the viable pairs at $\log_{10} c_1=-10.5$. Along the marked path, circles pass the criteria and crosses fail them. [Vector figure](manuscript/figures/viable-regions.pdf)

We then fit alternative expressions to one viable arctan–sine curve using exhaustive symbolic regression (ESR). The arctangent-power expression ranks **twelfth** among the six-node candidates. We select it for testing because it captures the rise and flattening of the reference curve with a different functional form. [Bartlett et al., Exhaustive Symbolic Regression](https://arxiv.org/abs/2211.11461)

![Reference potential and four symbolic-regression fits, including the selected arctangent-power expression](docs/figures/symbolic-fits.png)

The black curve is the reference potential. The green curve with open circles is the arctangent-power fit. The other curves show the three highest-ranked distinct functional forms. [Vector figure](manuscript/figures/symbolic-fits.pdf)

At its fitted coefficients, the arctangent-power potential gives a scalar spectral index above the adopted range and a fluctuation amplitude below it. Allowing its amplitude and shape to vary yields **480 viable coefficient triples**. Their tensor-to-scalar ratios range from **0.0512 to 0.0610**, compared with **0.00388** for the curve that suggested the family.

## Explore and reproduce

The paper follows the field trajectories and gives the twelve leading ESR expressions in Appendix B. The guide covers building the paper, repeating the searches and reading the results. [Paper](manuscript/study.pdf) · [Full ESR ranking](results/esr-ranking.csv) · [Reproduction guide](docs/reproduction.md) · [LaTeX source](manuscript/study.tex)
