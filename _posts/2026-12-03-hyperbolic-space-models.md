---
layout: post
title: Hyperbolic spaces
date: 2026-12-03 20:00:00 +0800
description: Bruno Martelli, An Introduction to Geometric Topology, Chapter 2.1
tags: hyperbolic
categories: math
---

<!-- Preserve exported HTML and LaTeX: Markdown formatting can rewrite math operators. -->

<!-- prettier-ignore-start -->

<body>
    <table class="title-block" style="margin-bottom: 2em">
      <tr>
        <td><table class="title-block" style="margin-top: 0.5em; margin-bottom: 0.5em">
          <tr>
            <td><font style="font-size: 168.2%"><strong>An Introduction to Geometric
            Topology</strong></font></td>
          </tr>
        </table><div class="compact-block" style="margin-top: 1em; margin-bottom: 1em">
          <table class="title-block">
            <tr>
              <td><p style="margin-top: 0.5em; margin-bottom: 0.5em">
                <div style="display: inline">
                  <span style="margin-left: 0pt"></span>
                </div>
                <table style="display: inline-table; vertical-align: middle">
                  <tbody><tr>
                    <td style="text-align: center; padding-left: 0em; padding-right: 0em; padding-bottom: 0em; padding-top: 0em; width: 100%"><center>
                      <p>
                        <class style="font-variant: small-caps">by Bruno Martelli</class>
                      </p>
                    </center></td>
                  </tr></tbody>
                </table>
              </p></td>
            </tr>
          </table>
        </div></td>
      </tr>
    </table>
    <h1 id="auto-1">2<span style="margin-left: 1em"></span>Hyperbolic Space<span style="margin-left: 1em"></span></h1>
    <p>
      在每个\(n \geq
      2\)维度都存在一个单连通完备Riemannian
      manifold
      带有常数截面曲率 \(1, 0,
      - 1\)。它们是球面
      \(S^n\)，欧氏空间
      \(\mathbb{R}^n\)，双曲空间
      \(\mathbb{H}^n\)。
    </p>
    <h3 id="auto-2">1<span style="margin-left: 1em"></span>The models of hyperbolic space<span style="margin-left: 1em"></span></h3>
    <h4 id="auto-3">1.1<span style="margin-left: 1em"></span>Hyperboloid<span style="margin-left: 1em"></span></h4>
    <p>
      球面\(S^n\)是\(\mathbb{R}^{n +
      1}\)中所有欧氏内积下模长为1的点的集合。类似地，我们定义
      \(\mathbb{H}^n\)为 \(\mathbb{R}^{n + 1}\)
      中所有模长为\(-
      1\)的点的集合，在 Lorentzian
      scalar
      product下。这个集合包括两个
      hyperboloid
      sheets，我们取其中一个。
    </p>
    <p style="margin-top: 1em">
      <strong>定义 <class style="font-style: normal">1</class>. </strong><i>The
      Lorentzian scalar product on \(\mathbb{R}^{n + 1}\) is:</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle \langle x, y \rangle = \sum_{i = 1}^n x_i y_i - x_{n +
        1} y_{n + 1} .\)
      </center></i>
    </p>
    <p>
      <i>It has signature \((n, 1)\). A vector \(x \in \mathbb{R}^{n + 1}\) is
      time-like, light-like, or space-like if \(\langle x, x \rangle\) is
      negative, null, or positive respectively. The hyperboloid model \(I^n\)
      is defined as follows:</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle I^n = \{ x \in \mathbb{R}^{n + 1} | \langle x, x
        \rangle = - 1, x_{n + 1} > 0
\} .\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">2</class>. </strong><i>Let
      \(\langle, \rangle\) be a scalar product on \(\mathbb{R}^{n + 1}\). The
      function \(f : \mathbb{R}^{n + 1} \rightarrow \mathbb{R}\) given by</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle f (x) = \langle x, x \rangle\)
      </center></i>
    </p>
    <p>
      <i>is everywhere smooth and has differential</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle d f_x (y) = 2 \langle x, y \rangle .\)
      </center></i>
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>推论 <class style="font-style: normal">3</class>. </strong><i>The
      hyperboloid \(I^n\) is a Riemannian manifold.</i>
    </p>
    <h4 id="auto-4">1.2<span style="margin-left: 1em"></span>Isometries of the hyperboloid<span style="margin-left: 1em"></span></h4>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">4</class>. </strong><i>The
      following equality holds:</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \operatorname{Isom} (I^n) = O^+ (n, 1) .\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">5</class>. </strong><i>The
      following equalities holds:</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle \operatorname{Isom} (S^n) = O (n + 1)\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \operatorname{Isom} (\mathbb{R}^n) = \{ x \mapsto A x
        + b|A \in O (n), b \in
\mathbb{R}^n \} .\)
      </center></i>
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>推论 <class style="font-style: normal">6</class>. </strong><i>Let \(M =
      S^n, \mathbb{R}^n,\) or \(\mathbb{H}^n\). Given two points \(p, q \in M\)
      and two frames at \(p, q\), there is a unique isometry that carries the
      first frame to the second.</i>
    </p>
    <h4 id="auto-5">1.3<span style="margin-left: 1em"></span>Subspaces<span style="margin-left: 1em"></span></h4>
    <p style="margin-top: 1em">
      <strong>定义 <class style="font-style: normal">7</class>. </strong><i>A
      \(k\)-dimensional subspace of \(\mathbb{R}^n, S^n, I^n\) is:</i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ul>
        <li>
          <p>
            an affine \(k\)-dimensional space in \(\mathbb{R}^n\),
          </p>
        </li>
        <li>
          <p>
            the intersection of a \((k + 1)\)-dimensional vector subspace of
            \(\mathbb{R}^{n + 1}\) with \(S^n\),
          </p>
        </li>
        <li>
          <p>
            the intersection of a \((k + 1)\)-dimensional vector subspace of
            \(\mathbb{R}^{n + 1}\) with \(I^n\), when it is non-empty.
          </p>
        </li>
      </ul></i>
    </div>
    <h4 id="auto-6">1.4<span style="margin-left: 1em"></span>Reflections<span style="margin-left: 1em"></span></h4>
    <p>
      
    </p>
    <h4 id="auto-7">1.5<span style="margin-left: 1em"></span>Lines<span style="margin-left: 1em"></span></h4>
    <p>
      A \(1\)-subspace is a line. We show that lines and geodesics are the same
      thing. Recall the hyperbolic trigonometric functions:
    </p>
    <center>
      \(\displaystyle \sinh (t) = \frac{e^t - e^{- t}}{2}, \quad \cosh (t) =
      \frac{e^t + e^{- t}}{2}
.\)
    </center>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">8</class>. </strong><i>A
      non-trivial complete geodesic in \(S^n, \mathbb{R}^n\) or
      \(\mathbb{H}^n\) is a line run at constant speed. Concretely, let \(p
      \in M\) be a point and \(v \in T_p M\) a unit vector. The geodesic
      \(\gamma\) exiting from \(p\) with velocity \(v\) is:</i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ul>
        <li>
          <p>
            \(\gamma (t) = \cos (t) \cdot p + \sin (t) \cdot v\) if \(M =
            S^n\)
          </p>
        </li>
        <li>
          <p>
            \(\gamma (t) = p + t \cdot v\) if \(M = \mathbb{R}^n\)
          </p>
        </li>
        <li>
          <p>
            \(\gamma (t) = \cosh (t) \cdot p + \sinh (t) \cdot v\) if \(M =
            I^n\).
          </p>
        </li>
      </ul></i>
    </div>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">9</class>. </strong><i>Let \(p, q
      \in M\) be two points, we have </i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ul>
        <li>
          <p>
            \(\cos (d (p, q)) = \langle p, q \rangle\) if \(M = S^n\),
          </p>
        </li>
        <li>
          <p>
            \(\cosh (d (p, q)) = - \langle p, q \rangle\) if \(M = I^n\).
          </p>
        </li>
      </ul></i>
    </div>
    <h4 id="auto-8">1.6<span style="margin-left: 1em"></span>The Poincare disc.<span style="margin-left: 1em"></span></h4>
    <p>
      We introduce two models of \(\mathbb{H}^n\), the disc and the
      half-space. The first model is the Poincare disc
    </p>
    <center>
      \(\displaystyle D^n = \{ x \in \mathbb{R}^n | \| x \| < 1 \} .\)
    </center>
    <p>
      The metric tensor on \(D^n\) is obviously not the Euclidean one of
      \(\mathbb{R}^n\), but instead is induced by a particular diffeomorphism
      between \(I^n\) and \(D^n\) that we construct now. 
    </p>
    <p>
      We identify \(\mathbb{R}^n\) with the horizontal hyperplane \(x_{n + 1}
      = 0\) in \(\mathbb{R}^{n + 1}\) and note that the projection towards \(P
      = (0, 0, \ldots, - 1)\) induces a bijection between \(I^n\) and the
      horizontal disc \(D^n \subset \mathbb{R}^n\). The projection \(p\) may
      be written as:
    </p>
    <center>
      \(\displaystyle p (x_1, \ldots, x_{n + 1}) = \frac{(x_1, \ldots,
      x_n)}{x_{n + 1} + 1}\)
    </center>
    <p>
      and is indeed a diffeomorphism \(p : I^n \rightarrow D^n\) that
      transports the metric tensor on \(I^n\) to some metric tensor \(g\) on
      \(D^n\).
    </p>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">10</class>. </strong><i>The
      metric tensor \(g\) at \(x \in D^n\) is:</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle g_x = \left( \frac{2}{1 - \| x \|^2} \right)^2 \cdot
        g_x^E\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>where \(g^E\) is the Euclidean metric tensor on \(D^n \subset
      \mathbb{R}^n\).</i>
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>命题 <class style="font-style: normal">11</class>. </strong><i>The
      \(k\)-subspaces in \(D^n\) are the intersections of \(D^n\) with
      \(k\)-spheres and \(k\)-planes of \(\mathbb{R}^n\) orthogonal to
      \(\partial D^n\).</i>
    </p>
    <h4 id="auto-9">1.7<span style="margin-left: 1em"></span>Inversions<span style="margin-left: 1em"></span></h4>
    <p>
      To construct our second conformal model we need to introduce a geometric
      transformation called inversion.
    </p>
    <p style="margin-top: 1em">
      <strong>定义 <class style="font-style: normal">12</class>. </strong><i>Let \(S =
      S (x_0, r)\) be the sphere in \(\mathbb{R}^n\) centered at \(x_0\) and
      with radius \(r\). The inversion along \(S\) is the map \(\varphi :
      \mathbb{R}^n \backslash x_0 \rightarrow \mathbb{R}^n \backslash x_0\)
      defined as follows:</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle \varphi (x) = x_0 + r^2 \frac{x - x_0}{\| x - x_0
        \|^2}\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>The map may be extended continuously on the whole sphere \(S^n\),
      identified with \(\mathbb{R}^n \cup \{ \infty \}\) through the
      stereographic projection, by setting \(\varphi (x_0) = \infty\) and
      \(\varphi (\infty) = x_0\).</i>
    </p>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">13</class>. </strong><i>The
      following hold:</i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ol>
        <li>
          <p>
            Every inversion is a smooth and anticonformal map;
          </p>
        </li>
        <li>
          <p>
            inversions send k-spheres and k-planes to k-spheres and k-planes.
          </p>
        </li>
      </ol></i>
    </div>
    <h4 id="auto-10">1.8<span style="margin-left: 1em"></span>The half-space model.<span style="margin-left: 1em"></span></h4>
    <p>
      We introduce another conformal model. The half-space model is the space
    </p>
    <center>
      \(\displaystyle H^n = \{ (x_1, \ldots, x_n) \in \mathbb{R}^n |x_n > 0 \}
      .\)
    </center>
    <p>
      It is obtained from the disc model \(D^n\) by an inversion in
      \(\mathbb{R}^n\) with center \(C = (0, \ldots, 0, - 1)\) and radius
      \(\sqrt{2}\). The boundary \(\partial H^n\) is the horizontal hyperplane
      \(\{ x_n = 0 \}\), to which we add the point \(\infty\) at infinity to
      get a bijective correspondence between \(\partial H^n\) and \(\partial
      D^n\) through the inversion.
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>命题 <class style="font-style: normal">14</class>. </strong><i>The
      half-space \(H^n\) is a conformal model for \(\mathbb{H}^n\). Its
      k-subspaces are the k-planes and k-spheres in \(\mathbb{R}^n\)
      orthogonal to \(\partial H^n\).</i>
    </p>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">15</class>. </strong><i>The
      metric tensor on \(H^n\) is:</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle g_x = \frac{1}{x_n^2} \cdot g^E\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>where \(g^E\) is the Euclidean metric tensor on \(H^n \subset
      \mathbb{R}^n\).</i>
    </p>
    <h4 id="auto-11">1.9<span style="margin-left: 1em"></span>Geodesics in the conformal models.<span
    style="margin-left: 1em"></span></h4>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">16</class>. </strong><i>The
      vertical geodesic in \(H^n\) passing through the point \((x_1, \ldots,
      x_{n - 1}, 1)\) at time \(t = 0\) pointing upward with unit speed
      is:</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \gamma (t) = (x_1, \ldots, x_{n - 1}, e^t) .\)
      </center></i>
    </p>
    <h4 id="auto-12">1.10<span style="margin-left: 1em"></span>The Klein model.<span style="margin-left: 1em"></span></h4>
    <p>
      There is a fourth model for the hyperbolic space that is some kind of
      intermediate version between the hyperboloid and the Poincare disc
      model.
    </p>
    <p>
      The Klein or projective model for \(\mathbb{H}^n\) is obtained by
      embedding the hyperboloid \(I^n\) inside \(\mathbb{R}\mathbb{P}^n\) via
      the projection \(\mathbb{R}^{n + 1} \backslash \{ 0 \} \rightarrow
      \mathbb{R}\mathbb{P}^n\). The image of this embedding is an open disc
      \(K^n \subset \mathbb{R}\mathbb{P}^n\) bounded by the quadric \(x_1^2 +
      \cdots + x_n^2 - x_{n + 1}^2 = 0\). We equip \(K^n\) with the metric
      tensor transported from \(I^n\), so that \(K^n\) is indeed a model for
      \(\mathbb{H}^n\).
    </p>
    <p>
      When read in the chart \(x_{n + 1} = 1\), the Klein model \(K^n\)
      becomes the open disc \(x_1^2 + \cdots + x_n^2 < 1\). It is like the
      Poincare disc \(D^n\), but with a different metric tensor.
    </p>
  </body>

<!-- prettier-ignore-end -->
