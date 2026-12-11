---
layout: post
title: Compactification and Isometry Group
date: 2026-12-11 19:00:00 +0800
description: Bruno Martelli, An Introduction to Geometric Topology, Chapter 2.2-2.3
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
    <h1 id="auto-1">2<span style="margin-left: 1em"></span>Hyperbolic space<span style="margin-left: 1em"></span></h1>
    <h2 id="auto-2">2<span style="margin-left: 1em"></span>Compactification and isometries of hyperbolic
    space<span style="margin-left: 1em"></span></h2>
    <p>
      通过添加一些无穷远处的点可以紧化双曲空间。紧化可以用来对双曲空间分成三类。我们也研究一些子空间的相互位置，并定义一些奇特的双曲对象：horospheres.
    </p>
    <h4 id="auto-3">1<span style="margin-left: 1em"></span>Points at infinity<span style="margin-left: 1em"></span></h4>
    <p style="margin-top: 1em">
      <strong>定义 <class style="font-style: normal">1</class>. </strong><i>The set
      \(\partial \mathbb{H}^n\) of the points at infinity in \(\mathbb{H}^n\)
      is the set of all geodesic half-lines, taken up to the following
      equivalence relation:</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle \gamma_1 \sim \gamma_2 \quad \Longleftrightarrow
        \sup_{t \in [0, + \infty)} \{
d (\gamma_1 (t), \gamma_2 (t)) \} < +
        \infty .\)
      </center></i>
    </p>
    <p>
      <i>We add its points at infinity to \(\mathbb{H}^n\) by defining</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \overline{\mathbb{H}^n} =\mathbb{H}^n \cup \partial
        \mathbb{H}^n .\)
      </center></i>
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>命题 <class style="font-style: normal">2</class>. </strong><i>On the
      disc model there is a natural 1-1 correspondence between \(\partial
      D^n\) and \(\partial \mathbb{H}^n\) and hence between \(\overline{D^n}\)
      and \(\overline{\mathbb{H}^n}\).</i>
    </p>
    <h4 id="auto-4">2<span style="margin-left: 1em"></span>The compactification.<span style="margin-left: 1em"></span></h4>
    <p>
      We can give \(\overline{\mathbb{H}^n}\) the topology of
      \(\overline{D^n}\) and in that way we have compactified \(\mathbb{H}^n\)
      by adding its points at infinity. The interior of
      \(\overline{\mathbb{H}^n}\) is \(\mathbb{H}^n\), and the points at
      infinity form a sphere \(\partial \mathbb{H}^n\).
    </p>
    <h4 id="auto-5">3<span style="margin-left: 1em"></span>Klein model.<span style="margin-left: 1em"></span></h4>
    <p>
      In the Klein model \(K^n \subset \mathbb{R}\mathbb{P}^n\), the
      compactification is obtained by adding the quadric \(\partial K^n = \{
      x_1^2 + \cdots + x_n^2 - x_{n + 1}^2 = 0 \}\), which is the image of the
      light cone in \(\mathbb{R}^{n + 1}\). Analogously, in the hyperboloid
      model \(I^n\) we may represent \(\partial I^n\) as the set of rays in
      the light cone.
    </p>
    <p>
      A nice feature of the Klein model is that the points \(x \in
      \mathbb{R}\mathbb{P}^n\) that lie "beyond the infinity", that
      is outside \(\overline{K^n}\), can also be given a natural geometric
      interpretation. One such \(x \in \mathbb{R}\mathbb{P}^n \backslash
      \overline{K^n}\) is a space-like ray in \(\mathbb{R}^{n + 1}\) and as
      such it defines a hyperplane \(x^{\perp}\) of signature \((n - 1, 1)\)
      in \(\mathbb{R}^{n + 1}\).
    </p>
    <h4 id="auto-6">4<span style="margin-left: 1em"></span>Incident, parallel, and ultraparallel
    subspaces.<span style="margin-left: 1em"></span></h4>
    <p>
      
    </p>
    <h4 id="auto-7">5<span style="margin-left: 1em"></span>The conformal sphere at infinity.<span style="margin-left: 1em"></span></h4>
    <p>
      The sphere at infinity \(\partial \mathbb{H}^n\) has no metric
      structure, but it has instead a conformal structure, that is a
      Riemannian structure considered up to conformal transformations. Before
      defining it we note the following.
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>命题 <class style="font-style: normal">3</class>. </strong><i>Every
      isometry \(\varphi : \mathbb{H}^n \rightarrow \mathbb{H}^n\) extends to
      a unique homeomorphism \(\varphi : \overline{\mathbb{H}^n} \rightarrow
      \overline{\mathbb{H}^n}\). An isometry \(\varphi\) is determined by its
      trace \(\varphi |_{\partial \mathbb{H}^n}\) at the boundary.</i>
    </p>
    <p>
      We give \(\partial \mathbb{H}^n\) the conformal structure of the sphere
      \(\partial D^n\). The group \(\operatorname{Isom} (\mathbb{H}^n)\) is
      generated by sphere inversions, which act conformally.
    </p>
    <h4 id="auto-8">6<span style="margin-left: 1em"></span>Elliptic, parabolic, and hyperbolic
    isometries.<span style="margin-left: 1em"></span></h4>
    <p>
      It is convenient to classify the isometries of \(\mathbb{H}^n\) into
      three types:
    </p>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">4</class>. </strong><i>Let
      \(\varphi\) be a non-trivial isometry of \(\mathbb{H}^n\). Precisely one
      of the following holds:</i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ol>
        <li>
          <p>
            \(\varphi\) has at least one fixed point in \(\mathbb{H}^n\),
          </p>
        </li>
        <li>
          <p>
            \(\varphi\) has no fixed points in \(\mathbb{H}^n\) and has
            exactly one in \(\partial \mathbb{H}^n\),
          </p>
        </li>
        <li>
          <p>
            \(\varphi\) has no fixed points in \(\mathbb{H}^n\) and has
            exactly two in \(\partial \mathbb{H}^n\).
          </p>
        </li>
      </ol></i>
    </div>
    <p>
      Isometries of type 1, 2, and 3 are called respectively elliptic,
      parabolic, and hyperbolic.
    </p>
    <h4 id="auto-9">7<span style="margin-left: 1em"></span>Horospheres.<span style="margin-left: 1em"></span></h4>
    <p>
      Parabolic transformations are related to some objects in
      \(\mathbb{H}^n\) called horospheres.
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>定义 <class style="font-style: normal">5</class>. </strong><i>Let \(p\)
      be a point in \(\partial \mathbb{H}^n\). A horosphere centered in \(p\)
      is a connected complete hypersurface orthogonal to all the lines exiting
      from \(p\).</i>
    </p>
    <p>
      Horospheres may be easily visualised in the half-space model \(H^n\) by
      sending \(p\) at infinity. The lines exiting from \(p\) are the
      Euclidean vertical lines and the horospheres centered at \(p\) are
      precisely the horizontal hyperplanes \(\{ x_n = k \}\) with \(k > 0\).
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>注意 <class style="font-style: normal">6</class>. </strong>Since the
      metric tensor \(g = \frac{1}{x_n^2} g^E\) is constant on each hyperplane
      \(\{ x_n = k \}\), each horosphere is isometric to the Euclidean
      \(\mathbb{R}^n\).
    </p>
    <p>
      The horospheres centered at \(p \neq \infty\) in \(\partial H^n\) or at
      any point \(p \in \partial D^n\) are precisely the Euclidean spheres
      tangent in \(p\) to the sphere at infinity. The horospheres in
      \(\mathbb{H}^n\) are circles and are called horocycles. The portion of
      \(\mathbb{H}^n\) delimited by a horosphere is called a horoball.
    </p>
    <p>
      Isometries with nice fixed points have nice expressions in the conformal
      models.
    </p>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">7</class>. </strong><i>Let
      \(\varphi\) be an isometry of \(\mathbb{H}^n\):</i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ol>
        <li>
          <p>
            if \(\varphi\) is elliptic with fixed point \(0 \in D^n\) then
          </p>
          <center>
            \(\displaystyle \varphi (x) = A x\)
          </center>
          <p>
            for some matrix \(A \in O (n)\);
          </p>
        </li>
        <li>
          <p>
            if \(\varphi\) is parabolic with fixed point \(\infty\) in \(H^n\)
            then
          </p>
          <center>
            \(\displaystyle \varphi (x, t) = (A x + b, t)\)
          </center>
          <p>
            for some matrix \(A \in O (n - 1)\) and some vector \(b\);
          </p>
        </li>
        <li>
          <p>
            if \(\varphi\) is hyperbolic with fixed points \(0\) and
            \(\infty\) in \(H^n\) then
          </p>
          <center>
            \(\displaystyle \varphi (x, t) = \lambda (A x, t)\)
          </center>
          <p>
            for some matrix \(A \in O (n - 1)\) and some positive scalar
            \(\lambda \neq 1\).
          </p>
        </li>
      </ol></i>
    </div>
    <p>
      DeepSeek
      Web：可以把这些结论理解成双曲等距的<strong>共轭标准型</strong>：先根据等距在无穷远边界
      \(\partial \mathbb{H}^n\)
      上的不动点个数分成椭圆/抛物/双曲三类，再用一个等距把不动点搬到标准位置（球模型的
      \(0\)，上半空间的 \(\infty,
      0\)），剩下的稳定子群就长成题中那些矩阵形式。公式本身不是“所有等距都长这样”，而是“每类都可共轭成这样的标准型”。
    </p>
    <h2 id="auto-10">3<span style="margin-left: 1em"></span>Isometry groups in dimensions two and
    three<span style="margin-left: 1em"></span></h2>
    <p>
      With the hyperboloid model the isometry group \(\operatorname{Isom}
      (\mathbb{H}^n)\) is the matrix group \(O^+ (n, 1)\). We now see that in
      dim \(n = 2\) and 3 the group \(\operatorname{Isom}^+ (\mathbb{H}^n)\)
      is also isomorphic to some familiar groups of \(2 \times 2\) matrices.
      We start with a concise tour on Mobius transformations.
    </p>
    <h3 id="auto-11">3.1<span style="margin-left: 1em"></span>Mobius transformations<span style="margin-left: 1em"></span></h3>
    <p>
      Let the Riemann sphere be \(S =\mathbb{C} \cup \{ \infty \}\),
      homeomorphic to \(S^2\). Consider the group
    </p>
    <center>
      \(\displaystyle \mathbb{P}\operatorname{SL}_2 (\mathbb{C})
      =\operatorname{SL}_2 (\mathbb{C}) /
\pm I =\operatorname{GL}_2
      (\mathbb{C}) / \{ \lambda I \}
=\mathbb{P}\operatorname{GL}_2
      (\mathbb{C})\)
    </center>
    <p>
      of all \(2 \times 2\) invertible complex matrices considered up to
      scalar multiplication. The group \(\mathbb{P}\operatorname{SL}_2
      (\mathbb{C})\) acts on \(S\) as follows: a matrix \(\left(
      \begin{array}{cc}
  a & b\\
  c & d
\end{array} \right) \in
      \mathbb{P}\operatorname{SL}_2 (\mathbb{C})\) determines the Mobius
      transformation
    </p>
    <center>
      \(\displaystyle z \mapsto \frac{a z + b}{c z + d}\)
    </center>
    <p>
      which is an orientation-preserving self-diffeomorphism of \(S\), and in
      fact also a biholomorphism.
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>例. </strong> Mobius transformations act freely and
      transitively on triples of distinct points in \(S\).
    </p>
    <p>
      A matrix also determines a Mobius anti-transformation
    </p>
    <center>
      \(\displaystyle z \mapsto \frac{a \bar{z} + b}{c \bar{z} + d}\)
    </center>
    <p>
      which is an orientation-reversing self-diffeomorphism of \(S\). The
      composition of two anti-transformations is a Mobius transformation.
      Transformations and anti-transformations together form a group
      \(\operatorname{Conf} (S)\) which contains the Mobius transformations
      as an index-two subgroup.
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>命题 <class style="font-style: normal">8</class>. </strong><i>Circle
      inversions and line reflections are both Mobius anti-transformations and
      generate \(\operatorname{Conf} (S)\).</i>
    </p>
    <h3 id="auto-12">3.2<span style="margin-left: 1em"></span>Mobius transformations of \(H^2\)<span
    style="margin-left: 1em"></span></h3>
    <p>
      We consider the half-plane \(H^2 \subset \mathbb{C}\) as \(H^2 = \{
      z|\mathfrak{I}z > 0 \}\) and denote by \(\operatorname{Conf} (H^2)\) the
      subgroup of \(\operatorname{Conf} (S)\) consisting of all maps that
      preserve \(H^2\).
    </p>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">9</class>. </strong><i>The maps
      in \(\operatorname{Conf} (H^2)\) are of the form</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle \begin{array}{rl}
  z \mapsto \frac{a z + b}{c z + d}
        & \quad \text{and} \quad z \mapsto \frac{a
  \bar{z} + b}{c \bar{z} +
        d}
\end{array}\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>with \(a, b, c, d \in \mathbb{R}\) and having \(a d - b c\) equal to
      1 and -1, respectively.</i>
    </p>
    <p>
      The Mobius transformations in \(\operatorname{Conf} (H^2)\) form a
      subgroup of index two which is naturally isomorphic to
    </p>
    <center>
      \(\displaystyle \mathbb{P}\operatorname{SL}_2 (\mathbb{R})
      =\operatorname{SL}_2 (\mathbb{R}) /
\pm I.\)
    </center>
    <p>
      An ordered triple of distinct points in \(\mathbb{R} \cup \infty\) is
      positive if they are oriented counterclockwise, like \(0, 1, \infty\).
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>命题 <class style="font-style: normal">10</class>.
      </strong><i>Inversions along circles and reflections along lines
      orthogonal to \(\mathbb{R}\) generate \(\operatorname{Conf} (H^2)\).</i>
    </p>
    <h3 id="auto-13">3.3<span style="margin-left: 1em"></span>Isometries of \(H^2\)<span style="margin-left: 1em"></span></h3>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>命题 <class style="font-style: normal">11</class>. </strong><i>We have
      \(\operatorname{Isom} (H^2) =\operatorname{Conf} (H^2)\).</i>
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>命题 <class style="font-style: normal">12</class>. </strong><i>A
      non-trivial isometry \(A \in \mathbb{P}\operatorname{SL}_2
      (\mathbb{R})\) is elliptic, parabolic, hyperbolic
      \(\Longleftrightarrow\) respectively \(| \operatorname{tr}A | < 2\), \(|
      \operatorname{tr}A | = 2\), \(| \operatorname{tr}A | > 2\).</i>
    </p>
    <h3 id="auto-14">3.4<span style="margin-left: 1em"></span>Isometries of \(H^3\)<span style="margin-left: 1em"></span></h3>
    <p>
      We have proved that \(\operatorname{Isom}^+ (H^2)
      =\mathbb{P}\operatorname{SL}_2 (\mathbb{R})\). Quite surprisingly, the
      isometry group \(\operatorname{Isom}^+ (H^3)\) is also isomorphic to a
      group of \(2 \times 2\) matrices! To prove this, we make the following
      identifications:
    </p>
    <center>
      \(\displaystyle \mathbb{R}^3 =\mathbb{C} \times \mathbb{R}= \{ (z, t) |z
      \in \mathbb{C}, t \in
\mathbb{R} \}\)
    </center>
    <p>
      hence \(H^3 = \{ (z, t) |t > 0 \}\). We also write \(\mathbb{C}\) for
      \(\mathbb{C} \times \{ 0 \}\). The boundary trace of an isometry of
      \(H^3\) is a homeomorphism of the Riemann sphere
    </p>
    <center>
      \(\displaystyle \partial H^3 =\mathbb{C} \cup \{ \infty \} = S.\)
    </center>
    <p style="margin-top: 1em">
      <strong>命题 <class style="font-style: normal">13</class>. </strong><i>The
      boundary trace induces an identification</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \operatorname{Isom} (H^3) =\operatorname{Conf} (S) .\)
      </center></i>
    </p>
    <p>
      In particular we have
    </p>
    <center>
      \(\displaystyle \operatorname{Isom}^+ (H^3)
      =\mathbb{P}\operatorname{SL}_2 (\mathbb{C}) .\)
    </center>
    <p>
      We will also henceforth identify these two groups. As above, the trace
      of an element in \(\mathbb{P}\operatorname{SL}_2 (\mathbb{C})\) is
      well-defined up to sign and carries some information.
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>命题 <class style="font-style: normal">14</class>. </strong><i>A
      non-trivial isometry \(A \in \mathbb{P}\operatorname{SL}_2
      (\mathbb{C})\) is elliptic, parabolic, hyperbolic if and only if
      respectively \(\operatorname{tr}A \in (- 2, 2)\), \(\operatorname{tr}A =
      \pm 2\), \(\operatorname{tr}A \in \mathbb{C}\backslash [- 2, 2]\).</i>
    </p>
    <p>
      Summing up, we have
    </p>
    <center>
      \(\displaystyle \operatorname{Isom}^+ (H^2)
      =\mathbb{P}\operatorname{SL}_2 (\mathbb{R}), \quad
\operatorname{Isom}^+
      (H^3) =\mathbb{P}\operatorname{SL}_2 (\mathbb{C}) .\)
    </center>
    <p>
      The group \(\mathbb{P}\operatorname{SL}_2 (\mathbb{R})\) acts directly
      on \(H^2\), while \(\mathbb{P}\operatorname{SL}_2 (\mathbb{C})\) acts on
      the boundary sphere of \(H^3\).
    </p>
    <h2 id="auto-15">4<span style="margin-left: 1em"></span>Geometry of hyperbolic space<span style="margin-left: 1em"></span></h2>
    <p>
      We study the geometry of \(\mathbb{H}^n\). We prove that
      \(\mathbb{H}^n\) has constant sectional curvature \(- 1\), that the
      distance function along lines is convex, we define convex combinations
      and barycenters, and study parallel transport along lines. Finally, we
      prove that \(\operatorname{Isom} (\mathbb{H}^n)\) is a unimodular Lie
      group.
    </p>
  </body>

<!-- prettier-ignore-end -->
