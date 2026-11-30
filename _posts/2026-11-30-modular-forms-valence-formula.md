---
layout: post
title: Modular forms, Introduction
date: 2026-11-25 20:50:00 +0800
description: Modular forms, chapter 1, Sarah Zerbes
tags: modular forms
categories: math
tikzjax: true
---

<!-- Preserve exported HTML and LaTeX: Markdown formatting can rewrite math operators. -->

<!-- prettier-ignore-start -->

<body>
    <table class="title-block" style="margin-bottom: 2em">
      <tr>
        <td><table class="title-block" style="margin-top: 0.5em; margin-bottom: 0.5em">
          <tr>
            <td><font style="font-size: 168.2%"><strong>Modular forms</strong></font></td>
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
                        <class style="font-variant: small-caps">by Sarah Zerbes</class>
                      </p>
                    </center></td>
                  </tr></tbody>
                </table>
              </p><p style="margin-top: 0.5em; margin-bottom: 0.5em">
                <div style="display: inline">
                  <span style="margin-left: 0pt"></span>
                </div>
                <table style="display: inline-table; vertical-align: middle">
                  <tbody><tr>
                    <td style="text-align: center; padding-left: 0em; padding-right: 0em; padding-bottom: 0em; padding-top: 0em; width: 100%"><center>
                      <p>
                        Spring semester 2021/22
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
    <h2 id="auto-1">1<span style="margin-left: 1em"></span>The modular group<span style="margin-left: 1em"></span></h2>
    <h3 id="auto-2">1.1<span style="margin-left: 1em"></span>The upper half plane<span style="margin-left: 1em"></span></h3>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Definition <class style="font-style: normal">1.1</class>. </strong><i>Let
      \(\mathcal{H}= \{ z \in \mathbb{C}: \mathfrak{I} (z) > 0 \}\) the upper
      half-plane.</i>
    </p>
    <p style="margin-top: 1em">
      <strong>Proposition <class style="font-style: normal">1.2</class>. </strong><i>The special
      linear group \(\operatorname{SL}_2 (\mathbb{R}) = \{ A \in
      \operatorname{GL}_2 (\mathbb{R}) :
\det A = 1 \}\) acts on
      \(\mathcal{H}\) via</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \left( \begin{array}{cc}
  a & b\\
  c & d
\end{array}
        \right) z = \frac{a z + b}{c z + d} .\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>Proof. </strong>For \(z \in \mathcal{H}\), \(\mathfrak{I} (z) >
      0\) and either \(c\) or \(d\) is nonzero, so \(c z + d \neq 0\).
      Moreover
    </p>
    <center>
      \(\displaystyle \mathfrak{I} \left( \frac{a z + b}{c z + d} \right) =
      \frac{1}{(c z + d)^2}
\mathfrak{I} ((a z + b) (c \bar{z} + d))\)
    </center>
    <p>
      Say \(z = x + i y\) for \(x, y \in \mathbb{R}\).
    </p>
    <center>
      \(\displaystyle \begin{array}{rl}
  \mathfrak{I} \left( \frac{a z + b}{c
      z + d} \right) & = \frac{1}{| c z + d
  |^2} \mathfrak{I}
      (\underbrace{(a x + b) (c x + d) + a c y^2}_{\in
  \mathbb{R}} + i
      \underbrace{(a d - b c)}_{= 1} y)\\
  & = \frac{1}{| c z + d |^2}
      \mathfrak{I} (z) > 0
\end{array}\)
    </center>
    <p>
      Therefore \(\frac{a z + b}{c z + d} \in \mathcal{H}\) for any \(z \in
      \mathcal{H}\), \(\left( \begin{array}{cc}
  a & b\\
  c & d
\end{array}
      \right) \in \operatorname{SL}_2 (\mathbb{R})\).
    </p>
    <p style="margin-bottom: 1em">
      Also it is easy to check that \(\left( \begin{array}{cc}
  1 & 0\\
  0 &
      1
\end{array} \right) z = z\) and \(A (B z) = (A B) z\) for any \(z \in
      \mathcal{H}\) and for any \(A, B \in \operatorname{SL}_2 (\mathbb{R})\).
      Thus \(\operatorname{SL}_2 (\mathbb{R})\) acts on \(\mathcal{H}\).<span
      style="margin-left: 1em"></span>\(\Box\)
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Note <class style="font-style: normal">1.3</class>. </strong>The matrix \(\left(
      \begin{array}{cc}
  - 1 & 0\\
  0 & - 1
\end{array} \right) \in
      \operatorname{SL}_2 (\mathbb{R})\) acts trivially on \(\mathcal{H}\), so
      the action of \(\operatorname{SL}_2 (\mathbb{R})\) on \(\mathcal{H}\)
      factors through the quotient \(\operatorname{PSL}_2 (\mathbb{R})
      =\operatorname{SL}_2 (\mathbb{R}) / (\pm 1)\), the projective special
      linear group.
    </p>
    <p style="margin-top: 1em">
      <strong>Definition <class style="font-style: normal">1.4</class>. </strong><i>The automorphy
      factor is the function</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle j : \operatorname{SL}_2 (\mathbb{R}) \times
        \mathcal{H} \rightarrow
\mathbb{C},\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle (g, z) \mapsto c z + d \quad \operatorname{for}g =
        \left( \begin{array}{cc}
  a & b\\
  c & d
\end{array} \right)\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>Proposition <class style="font-style: normal">1.5</class>. </strong><i>For any \(k
      \in \mathbb{Z}\), we can define a right action of \(\operatorname{SL}_2
      (\mathbb{R})\) on the set of holomorphic functions \(\mathcal{H}
      \rightarrow \mathbb{C}\) given by</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle (f|_k g) (z) := j (g, z)^{- k} f (g z)\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>where \(f : \mathcal{H} \rightarrow \mathbb{C}\) holomorphic, \(g =
      \left( \begin{array}{cc}
  a & b\\
  c & d
\end{array} \right) \in
      \operatorname{SL}_2 (\mathbb{R})\). We will call this the <b>weight k
      action</b>.</i>
    </p>
    <p style="margin-top: 1em">
      <strong>Proof. </strong>First we need to show that \(f|_k g\) is a
      well-defined holomorhpic function \(\mathcal{H} \rightarrow
      \mathbb{C}\). But this is obvious since \(c z + d \neq 0\) and \(g z \in
      \mathcal{H}\) for all \(z \in \mathcal{H}\). Clearly also the equation
      \(f|_k 1 = f\) holds. Therefore it remains to show \((f|_k g) |_k h =
      f|_k (g h)\) for arbitrary \(g, h \in \operatorname{SL}_2
      (\mathbb{R})\). The left hand side of the equation can be rewritten as 
    </p>
    <center>
      \(\displaystyle \begin{array}{rl}
  (f|_k g) |_k h & = j (h, z)^{- k}
      ((f|_k g) (h z))\\
  & = j (h, z)^{- k} j (g, h z)^{- k} f (g (h
      z))
\end{array}\)
    </center>
    <p>
      and the right hand side results in
    </p>
    <center>
      \(\displaystyle f|_k (g h) = j (g h, z)^{- k} f ((g h) z) .\)
    </center>
    <p style="margin-bottom: 1em">
      We already know \((g h) z = g (h z)\). So it remains to show \(j (g h,
      z) = j (h, z) j (g, h z)\). This is the so called <b>cocycle
      relation</b> and can be checked easily.<span style="margin-left: 1em"></span>\(\Box\)
    </p>
    <h3 id="auto-3">1.2<span style="margin-left: 1em"></span>The modular group<span style="margin-left: 1em"></span></h3>
    <p style="margin-top: 1em">
      <strong>Definition <class style="font-style: normal">1.6</class>. </strong><i>The modular
      group is the group</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle \operatorname{SL}_2 (\mathbb{Z}) = \left\{ A = \left(
        \begin{array}{cc}
  a & b\\
  c & d
\end{array} \right) ; a, b, c, d
        \in \mathbb{Z}, \det (A) = 1 \right\} .\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>The projective modular group is \(\operatorname{PSL}_2 (\mathbb{Z})
      =\operatorname{SL}_2 (\mathbb{Z}) / (\pm 1)\).</i>
    </p>
    <p style="margin-top: 1em">
      <strong>Theorem <class style="font-style: normal">1.7</class>. </strong><i></i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ol>
        <li>
          <p>
            The group \(\operatorname{SL}_2 (\mathbb{Z})\) is generated by \(S
            = \left( \begin{array}{cc}
  0 & - 1\\
  1 & 0
\end{array}
            \right)\) and \(T = \left( \begin{array}{cc}
  1 & 1\\
  0 &
            1
\end{array} \right) .\)
          </p>
        </li>
        <li>
          <p>
            Every orbit of \(\operatorname{SL}_2 (\mathbb{Z})\) acting on
            \(\mathcal{H}\) contains a point of the set \(D\) defined by
          </p>
          <center>
            \(\displaystyle D = \left\{ z \in \mathcal{H}: - \frac{1}{2} \leq
            \mathfrak{R} (z) \leq
\frac{1}{2} \text{ and } | z | \geq 1
            \right\} .\)
          </center>
        </li>
        <li>
          <p>
            If \(z \in D\) and \(g z \in D\) for some \(g \in
            \operatorname{SL}_2 (\mathbb{Z})\), then either \(g = \pm 1\) and
            \(g z = z\) or \(z\) lies on the boundary of \(D\).
          </p>
        </li>
        <li>
          <p>
            The stabilizer of \(z \in \mathcal{H}\) in \(\operatorname{PSL}_2
            (\mathbb{Z})\) is trivial unless \(z\) is in the orbit of \(i\) or
            in the orbit of \(\rho = e^{2 \pi i / 3}\).
          </p>
        </li>
      </ol></i>
    </div>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Proof. </strong>See the 4 steps elegent argument of Serre.<span
      style="margin-left: 1em"></span>\(\Box\)
    </p>
    <p style="margin-top: 1em">
      <strong>Remark <class style="font-style: normal">1.8</class>. </strong>We have seen in the
      proof of Theorem 1.7 that \(\operatorname{SL}_2 (\mathbb{Z})\) is
      generated by the elements \(S\) and \(T\). These satisfy the relations
    </p>
    <center>
      \(\displaystyle S^4 =\operatorname{Id} \quad (S T)^3 = S^2,\)
    </center>
    <p>
      and one can show that these generate all the relations, i.e. that
    </p>
    <center>
      \(\displaystyle \langle S, T|S^4, S^{- 2} (S T)^3 \rangle\)
    </center>
    <p style="margin-bottom: 1em">
      is a <b>presentation</b> of the group \(\operatorname{SL}_2
      (\mathbb{Z})\).
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Remark <class style="font-style: normal">1.9</class>. </strong>The set \(D\) is
      called the <b>fundamental domain</b>. The figure below represents \(D\)
      itself and the transforms of \(D\) by some group elements of
      \(\operatorname{SL}_2 (\mathbb{Z})\). Part (c) of the theorem shows that
      two sets \(g D\) and \(g' D\) where \(g, g' \in \operatorname{SL}_2
      (\mathbb{Z})\) are either equal (if \(g' = \pm g\)) or only intersect
      along their edges. Furthermore part (a) implies that \(\mathcal{H}\) is
      covered by the sets \(\{ \operatorname{gD}: g \in \operatorname{SL}_2
      (\mathbb{Z}) \}\): they form a <b>tesselation</b> of \(\mathcal{H}\).
    </p>
    <figure style="margin: 1em 0; overflow-x: auto; text-align: center" aria-label="Fundamental domain D and tessellation of the upper half-plane by SL_2(Z)">
      <script type="text/tikz" data-tex-packages='{ "amsmath": "", "amssymb": "" }'>
        \begin{tikzpicture}[scale=3.2, >=stealth]
          \pgfmathsetmacro{\rhy}{sqrt(3)/2}
          \pgfmathsetmacro{\rys}{sqrt(3)/6}

          \clip (-1.52, -0.25) rectangle (1.52, 2.12);

          \begin{scope}
            \clip (-0.5, 2.05) -- (-0.5, \rhy)
              arc[start angle=120, end angle=60, radius=1]
              -- (0.5, 2.05) -- cycle;
            \foreach \t in {-1.2,-1.13,...,2.2} {
              \draw[gray!65, thin] (-0.6, \t) -- (0.6, \t + 1.2);
            }
          \end{scope}

          \begin{scope}
            \clip (-1.5, -0.25) rectangle (1.5, 2.12);
            \draw[thick] (1, 0) arc[start angle=0, end angle=180, radius=1];
            \draw[thick] (0, 0) arc[start angle=0, end angle=180, radius=1];
            \draw[thick] (2, 0) arc[start angle=0, end angle=180, radius=1];
            \draw[thick] (1.5, \rhy) arc[start angle=120, end angle=180, radius=1];
            \draw[thick] (-1, 0) arc[start angle=0, end angle=60, radius=1];
            \draw[thick] (-1/2, \rys) arc[start angle=60, end angle=180, radius=1/3];
            \draw[thick] (0, 0) arc[start angle=0, end angle=120, radius=1/3];
            \draw[thick] (1/2, \rys) arc[start angle=60, end angle=180, radius=1/3];
            \draw[thick] (1, 0) arc[start angle=0, end angle=120, radius=1/3];
          \end{scope}

          \draw[thick] (-1.52, 0) -- (1.52, 0);
          \draw[thick] (-0.5, \rys) -- (-0.5, 2.05);
          \draw[thick] (0.5, \rys) -- (0.5, 2.05);
          \draw[thick] (-1.5, \rhy) -- (-1.5, 2.05);
          \draw[thick] (1.5, \rhy) -- (1.5, 2.05);

          \node at (0, 1.38) {$D$};
          \node at (-0.95, 1.38) {$T^{-1}$};
          \node at (0.95, 1.38) {$T$};
          \node at (-1, 0.68) {\small $T^{-1}S$};
          \node at (0, 0.72) {$S$};
          \node at (1, 0.68) {\small $TS$};
          \node at (-0.75, 0.4) {\small $STS$};
          \node at (-0.33, 0.4) {\small $ST$};
          \node at (0.33, 0.4) {\small $ST^{-1}$};
          \node at (0.72, 0.4) {\small $ST^{-1}S$};

          \fill (0, 1) circle (0.75pt) node[above right, xshift=1pt] {\small $i$};
          \fill (-0.5, \rhy) circle (0.75pt);
          \node[above left] at (-0.58, \rhy+0.15) {\small $\rho$};
          \draw[->, thin] (-0.58, \rhy+0.18) -- (-0.51, \rhy+0.02);

          \node[below] at (-1, 0) {\small $-1$};
          \node[below] at (0, 0) {\small $0$};
          \node[below] at (1, 0) {\small $+1$};
        \end{tikzpicture}
      </script>
    </figure>
    <h3 id="auto-4">1.3<span style="margin-left: 1em"></span>Modular forms and modular functions<span
    style="margin-left: 1em"></span></h3>
    <p style="margin-top: 1em">
      <strong>Definition <class style="font-style: normal">1.10</class>. </strong><i>A <b>weakly
      modular function of weight k and level 1</b> is a meromorphic function
      \(\mathcal{H} \rightarrow \mathbb{C}\) such that \(f|_k \alpha = f\) for
      all \(\alpha \in \operatorname{SL}_2 (\mathbb{Z})\), or equivalently</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle f \left( \frac{a z + b}{c z + d} \right) = (c z + d)^k
        f (z)\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>for all \(z \in \mathcal{H}\) and for all \(\left( \begin{array}{cc}

      a & b\\
  c & d
\end{array} \right) \in \operatorname{SL}_2
      (\mathbb{Z})\).</i>
    </p>
    <p style="margin-top: 1em">
      <strong>Note <class style="font-style: normal">1.11</class>. </strong>Since
      \(\operatorname{SL}_2 (\mathbb{Z})\) is generated by the matrices \(S\)
      and \(T\), it is sufficient to check invariance under these two
      matrices, i.e. that
    </p>
    <center>
      \(\displaystyle f (z + 1) = f (z) \quad \operatorname{and} \quad f (- 1
      / z) = z^k f (z)\)
    </center>
    <p style="margin-bottom: 1em">
      for all \(z \in \mathcal{H}\).
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Lemma <class style="font-style: normal">1.12</class>. </strong><i>There are no
      nonzero weakly modular functions of odd weight.</i>
    </p>
    <p>
      Define the function
    </p>
    <center>
      \(\displaystyle \begin{array}{rl}
  q : & \mathcal{H} \rightarrow
      \mathbb{C}\\
  & z \mapsto \exp (2 \pi i z) .
\end{array}\)
    </center>
    <p style="margin-top: 1em">
      <strong>Example <class style="font-style: normal">1.13</class>. </strong>Now let \(f\) be
      weakly periodic of weight \(k\). Then \(f\) is periodic with period 1,
      so it can be written in the form
    </p>
    <center>
      \(\displaystyle f (z) = \tilde{f} (\exp (2 \pi i z)),\)
    </center>
    <p>
      where \(\tilde{f}\) is a meromorphic function on the punctuated unit
      disk
    </p>
    <p style="margin-bottom: 1em">
      <center>
        \(\displaystyle D^{\ast} = \{ q \in \mathbb{C}: 0 < | q | < 1 \} .\)
      </center>
    </p>
    <p style="margin-top: 1em">
      <strong>Note <class style="font-style: normal">1.14</class>. </strong>The function
      \(\tilde{f}\) is defined by
    </p>
    <center>
      \(\displaystyle \tilde{f} (q) = f \left( \frac{\log q}{2 \pi i} \right)
      .\)
    </center>
    <p style="margin-bottom: 1em">
      Although the logarithm is multi-valued, but choosing a different value
      of the logarithm is the same as adding an integer to \(\frac{\log q}{2
      \pi i}\). The periodicity of \(f\) hence implies that \(\tilde{f} (q)\)
      does not depend on the chosen value of the logarithm.
    </p>
    <p style="margin-top: 1em">
      <strong>Note <class style="font-style: normal">1.15</class>. </strong>Any weakly modular
      function can be written as
    </p>
    <center>
      \(\displaystyle f (z) = \sum_{n = - \infty}^{\infty} a_n q^n\)
    </center>
    <p style="margin-bottom: 1em">
      for some \(a_n \in \mathbb{C}\) where \(q = e^{2 \pi i z}\); we call
      this the <i>q-expansion</i> of \(f\). This is just the Laurent series of
      \(\tilde{f}\) around \(q = 0\), which converges for \(0 < | q | <
      \varepsilon\) for \(\varepsilon\) sufficiently small (\(\Leftrightarrow
      \mathfrak{I} (z) \gg 0\)).
    </p>
    <p style="margin-top: 1em">
      <strong>Definition <class style="font-style: normal">1.16</class>. </strong><i></i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ul>
        <li>
          <p>
            We say that \(f\) is meromorphic at \(\infty\) if \(a_n = 0\) for
            \(n < - N\) and some \(N \in \mathbb{N}\).
          </p>
        </li>
        <li>
          <p>
            We say that \(f\) is holomorphic at \(\infty\) if \(a_n = 0\) for
            \(n < 0\). In this case, we define the value of \(f\) at
            \(\infty\) to be \(f (\infty) = \tilde{f} (0) = a_0\).
          </p>
        </li>
      </ul></i>
    </div>
    <p style="margin-top: 1em">
      <strong>Definition <class style="font-style: normal">1.17</class>. </strong><i>Let \(f\) be
      a weakly modular function of weight \(k\) and level 1.</i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ol>
        <li>
          <p>
            If \(f\) is meromorphic on \(\mathcal{H} \cup \{ \infty \}\) we
            say f is a <b>modular function</b> (of weight k and level 1).
          </p>
        </li>
        <li>
          <p>
            If \(f\) is holomorphic on \(\mathcal{H} \cup \{ \infty \}\) we
            say \(f\) is a <b>modular form</b> (of weight k and level 1).
          </p>
        </li>
        <li>
          <p>
            If \(f\) is holomorphic on \(\mathcal{H} \cup \{ \infty \}\) and
            \(f (\infty) = 0\) we say \(f\) is a <b>cuspidal modular form</b>
            or <b>cusp form</b>.
          </p>
        </li>
      </ol></i>
    </div>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Note <class style="font-style: normal">1.18</class>. </strong>If \(f\) and \(g\) are
      modular forms (resp. modular functions) of level 1 and weights \(k\) and
      \(l\), then the product \(f g\) is a modular form (resp. modular
      function) of weight \(k + l\).
    </p>
    <h3 id="auto-5">1.4<span style="margin-left: 1em"></span>Eisenstein series<span style="margin-left: 1em"></span></h3>
    <p style="margin-top: 1em">
      <strong>Definition <class style="font-style: normal">1.19</class>. </strong><i>Let \(k \geq
      4\) even. Define the Eisenstein series of weight \(k\) to be the
      function \(G_k : \mathcal{H} \rightarrow \mathbb{C}\) given by</i>
    </p>
    <div style="margin-bottom: 1em">
      <i><table width="100%">
        <tr>
          <td width="100%" align="center">\(\displaystyle G_k (z) = \sum_{(m, n) \in
          \mathbb{Z}^2 \backslash \{ 0 \}} \frac{1}{(m z +
n)^k}\)</td>
          <td align="right">(1.1)</td>
        </tr>
      </table></i>
    </div>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Proposition <class style="font-style: normal">1.20</class>. </strong><i> Let \(U\)
      be an open subset of \(\mathbb{C}\), and let \((f_n)_n \geq 0\) be a
      sequence of holomorphic functions on \(U\) that converges uniformly on
      compact subsets of \(U\). Then the limit function \(U \rightarrow
      \mathbb{C}\) is holomorphic.</i>
    </p>
    <p style="margin-top: 1em">
      <strong>Lemma <class style="font-style: normal">1.21</class>. </strong><i>The series
      defining \(G_k (z)\) converges absolutely and unoformly on subsets of
      \(\mathcal{H}\) of the form</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle R_{r, s} = \{ x + i y : | x | \leq r, y \geq s \} .\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>It hence converges to a holomorphic function on \(\mathcal{H}\).</i>
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Remark <class style="font-style: normal">1.22</class>. </strong>The proof fails for
      \(k = 2\). We will come back to this issue later.
    </p>
    <p style="margin-top: 1em">
      <strong>Proposition <class style="font-style: normal">1.23</class>. </strong><i>For every
      even integer \(k \geq 4\), the function \(G_k\) is a modular form of
      weight \(k\) and level 1. The q-expansion of \(G_k\) is given by</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle G_k (z) = 2 \zeta (k) + \frac{2 \cdot (2 \pi i)^k}{(k
        - 1) !} \cdot \sum_{n =
1}^{\infty} \sigma_{k - 1} (n) q^n\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>where \(\zeta (k) = \sum_{n = 1}^{\infty} \frac{1}{n^k}\)(the Riemann
      zeta function) and \(\sigma_{k - 1} (n) = \sum_{d|n} d^{k - 1}\).</i>
    </p>
    <p style="margin-top: 1em">
      <strong>Proof. </strong>One easily checks that \(G_k (z + 1) = G_k
      (z)\). Moreover, we have
    </p>
    <center>
      \(\displaystyle \begin{array}{rl}
  G_k \left( - \frac{1}{z} \right) & =
      \sum_{(m, n) \in \mathbb{Z}^2
  \backslash \{ 0 \}} \frac{1}{\left( m
      \left( - \frac{1}{z} \right) + n
  \right)^k}\\
  & = z^k \sum_{(m, n)
      \in \mathbb{Z}^2 \backslash \{ 0 \}} \frac{1}{(- m + n
  z)^k}\\
  & =
      z^k G_k (z) .
\end{array}\)
    </center>
    <p>
      Hence \(G_k |_k S = G_k\), \(G_k |_k T = G_k\), so \(G_k |_k \alpha =
      G_k\) for all \(\alpha \in \operatorname{SL}_2 (\mathbb{Z})\) by Theorem
      1.7. Thus \(G_k\) is a weakly modular function of weight \(k\) and level
      1.
    </p>
    <p>
      It remains to show that \(G_k\) is holomorphic at \(\infty\). Therefore
      we will determine the q-expansion of \(G_k\). Consider the formular
      \(\sum_{n \in \mathbb{Z}} \frac{1}{z + n} = \pi \cdot \cot (\pi z)\).
      Thus we obtain
    </p>
    <center>
      \(\displaystyle \sum_{n \in \mathbb{Z}} \frac{1}{z + n} = \pi \cdot \cot
      (\pi z) = i \pi
\left( \frac{e^{2 \pi i z} + 1}{e^{2 \pi i z} - 1}
      \right) = i \pi \left( 1 +
\frac{2}{q - 1} \right) = i \pi - 2 \pi i
      \sum_{n = 1}^{\infty} q^n\)
    </center>
    <p>
      where \(q = e^{2 \pi i z}\). Differentiating \((k - 1)\) times with
      respect to \(z\), and using that \(\frac{\partial}{\partial z} = 2 \pi i
      q \frac{\partial}{\partial q}\), leads to
    </p>
    <center>
      \(\displaystyle \begin{array}{rl}
  \sum_{n \in \mathbb{Z}} \frac{- (k -
      1) !}{(z + n)^k} & = \frac{\partial^{k
  - 1}}{\partial z^{k - 1}}
      \left( i \pi - 2 \pi i \sum_{n = 0}^{\infty} q^n
  \right)\\
  & = - 2
      \pi i \sum_{n = 1}^{\infty} (2 \pi i n)^{k - 1} q^n\\
  & = - (2 \pi
      i)^k \sum_{n = 1}^{\infty} n^{k - 1} q^n
\end{array}\)
    </center>
    <p>
      Hence we get
    </p>
    <center>
      \(\displaystyle t_k (z) := \sum_{n \in \mathbb{Z}} \frac{1}{(z + n)^k} =
      \frac{(2 \pi i)^k}{(k
- 1) !} \sum_{n = 1}^{\infty} n^{k - 1} e^{2 \pi i
      n z} .\)
    </center>
    <p>
      Now we can split up the original sum into two parts, one where \(m = 0\)
      and one where \(m \neq 0\). Afterwards we will simplify both parts using
      symmetry (remember \(k\) is even) of the sums and the above formula
    </p>
    <center>
      \(\displaystyle \begin{array}{rl}
  G_k (z) & =\\
  & =\\
  & = 2 \zeta
      (k) + \frac{2 \cdot (2 \pi i)^k}{(k - 1) !} \sum_{m =
  1}^{\infty}
      \sum_{n = 1}^{\infty} n^{k - 1} q^{n m}
\end{array}\)
    </center>
    <p>
      From there we obtain the proposed \(q\)-expansion by resorting the last
      term
    </p>
    <center>
      \(\displaystyle G_k (z) = 2 \zeta (k) + \frac{2 \cdot (2 \pi i)}{(k - 1)
      !} \sum_{l =
1}^{\infty} \underbrace{\sum_{d|l} d^{k - 1}
      q^l}_{\sigma_{k - 1}  (l)}\)
    </center>
    <p style="margin-bottom: 1em">
      And since \(G_k\) has a \(q\)-expansion without any negative powers of
      \(q\), \(G_k\) is holomorphic at \(\infty\). Thus \(G_k\) is indeed a
      modular form.<span style="margin-left: 1em"></span>\(\Box\)
    </p>
    <p style="margin-top: 1em">
      <strong>Definition <class style="font-style: normal">1.24</class>. </strong><i>The Bernoulli
      numbers are the rational numbers \(B_k\), for \(k \geq 0\), defined by
      the equation</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \frac{t}{\exp (t) - 1} = \sum_{k = 0}^{\infty}
        \frac{B_k}{k!} t^k \in
\mathbb{Q} [[t]] .\)
      </center></i>
    </p>
    <p>
      
    </p>
    <p style="margin-top: 1em">
      <strong>Lemma <class style="font-style: normal">1.25</class>. </strong><i>We have</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle B_k \neq 0 \Leftrightarrow k = 1 \text{ or
        }
k\operatorname{is}\operatorname{even}.\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>Lemma <class style="font-style: normal">1.26</class>. </strong><i>If \(k \geq 2\) is
      an even integer, then</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \zeta (k) = - \frac{(2 \pi i)^k B_k}{2 \cdot k!} .\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>Definition <class style="font-style: normal">1.27</class>. </strong><i>Let \(k \geq
      4\) be even. The normalized Eisenstein series of weight k is given
      by</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle E_k (z) = \frac{1}{2 \zeta (k)} G_k (z) = 1 - \frac{2
        k}{B_k} \sum_{n =
1}^{\infty} \sigma_{k - 1} (n) q^n .\)
      </center></i>
    </p>
    <h3 id="auto-6">1.5<span style="margin-left: 1em"></span>The valence formula<span style="margin-left: 1em"></span></h3>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Definition <class style="font-style: normal">1.28</class>. </strong><i>Let \(f \neq
      0\) be a meromorphic function \(\mathcal{H} \rightarrow \mathbb{C}\) and
      let \(P \in \mathcal{H}\). The unique integer \(n\) such that \((z -
      P)^n f (z)\) is holomorphic and non-vanishing at \(P\) is called the
      <b>order of </b>\(f\) at \(P\) and denoted by \(v_p (f)\). We say \(f\)
      has a zero of order n at \(P\) if \(n\) is positive, and f has a pole of
      order n at P if n is negative.</i>
    </p>
    <p style="margin-top: 1em">
      <strong>Definition <class style="font-style: normal">1.29</class>. </strong><i>Consider the
      Laurent expansion of \(f\) around P</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle f (z) = \sum_{n \geq n_0} c_n (z - P)^n .\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>Then the residue of f at P is \(\operatorname{Res}_P (f) = c_{- 1}
      \in \mathbb{C}\).</i>
    </p>
    <p style="margin-top: 1em">
      <strong>Lemma <class style="font-style: normal">1.30</class>. </strong><i>If \(f\) is
      meromorphic around a point \(P\), then</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \operatorname{Res}_P (f' / f) = v_P (f) .\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>Theorem <class style="font-style: normal">1.31</class>. </strong><i>(Cauchy's
      integral formula) Let \(g\) be a holomorphic function on an open subset
      \(U \subseteq \mathbb{C}\) and let \(C\) be a contour in \(U\). Then for
      each \(P \in U\), we have</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \int_C \frac{g (z)}{z - P} d z = 2 \pi i \cdot g (P)
        .\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>Corollary <class style="font-style: normal">1.32</class>. </strong><i>Let \(C (P, r,
      \alpha)\) be an arc of a circle of radius \(r\) and angle \(\alpha\)
      around a point \(P\). If \(g\) is holomorphic at \(P\), then</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \lim_{r \rightarrow 0} \int_{C (P, r, \alpha)} \frac{g
        (z)}{z - P} d z =
\alpha i \cdot g (P) .\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>Theorem <class style="font-style: normal">1.33</class>. </strong><i>(Argument
      principle) Let \(f\) be a meromorphic function on an open subset \(U
      \subseteq \mathbb{C}\), and let \(C\) be a contour in \(U\) not passing
      through any zeros or poles of \(f\). Then</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \int_C \frac{f' (z)}{f (z)} d z = 2 \pi i \sum_{P \in
        \operatorname{int} (C)}
v_P (f) .\)
      </center></i>
    </p>
    <p style="margin-top: 1em">
      <strong>Lemma <class style="font-style: normal">1.34</class>. </strong><i>By Lemma 1.30, we
      have </i>
    </p>
    <div style="margin-bottom: 1em">
      <i><table width="100%">
        <tr>
          <td width="100%" align="center">\(\displaystyle \int_C \frac{f' (z)}{f (z)} d z =
          2 \pi i \sum_{P \in \operatorname{int} (C)}
\operatorname{Res}_P (f'
          / f) .\)</td>
          <td align="right">(1.2)</td>
        </tr>
      </table></i>
    </div>
    <p style="margin-top: 1em">
      <strong>Corollary <class style="font-style: normal">1.35</class>. </strong><i>Let \(C (P, r,
      \alpha)\) be an arc of a circle of radius r and angle \(\alpha\) around
      a point \(P\). If \(f\) is meromorphic at \(P\), then</i>
    </p>
    <p style="margin-bottom: 1em">
      <i><center>
        \(\displaystyle \lim_{r \rightarrow 0} \int_{C (P, r, \alpha)}
        \frac{f' (z)}{f (z)} d z =
\alpha i \cdot v_P (f) .\)
      </center></i>
    </p>
    <p>
      Now assume that \(f\) is a weakly modular function (of weight \(k\) and
      level 1).
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Remark <class style="font-style: normal">1.36</class>. </strong>Since \(f|_k \alpha
      = f\) for all \(\alpha \in \operatorname{SL}_2 (\mathbb{Z})\), we have
      \(v_{\alpha P} (f) = v_P (f)\). Hence \(v_P (f)\) is well-defined for
      \(P\) being a \(\operatorname{SL}_2 (\mathbb{Z})\) orbit in
      \(\mathcal{H}\).
    </p>
    <p>
      Moreover, if \(f\) is meromorphic at \(\infty\), we can define the order
      of \(f\) at \(\infty\) by
    </p>
    <center>
      \(\displaystyle v_{\infty} (f) := v_0 (\tilde{f}) .\)
    </center>
    <p>
      The following theorem is fundamental for studying the spaces of modular
      forms:
    </p>
    <p style="margin-top: 1em">
      <strong>Theorem <class style="font-style: normal">1.37</class>. </strong><i>(The valence
      formula) Let \(f \neq 0\) be a modular function of weight k and level 1.
      Then f has finitely many \(\operatorname{SL}_2 (\mathbb{Z})\)-orbits of
      zeros and poles in \(\mathcal{H}\), and</i>
    </p>
    <i><table width="100%">
      <tr>
        <td width="100%" align="center">\(\displaystyle v_{\infty} (f) + \frac{1}{2} v_i (f)
        + \frac{1}{3} v_{\rho} (f) + \sum_{P \in
W} v_P (f) =
        \frac{k}{12},\)</td>
        <td align="right">(1.3)</td>
      </tr>
    </table></i>
    <p style="margin-bottom: 1em">
      <i>where \(\rho = e^{2 \pi i / 3}\) and \(W\) is the set of all
      \(\operatorname{SL}_2 (\mathbb{Z})\)-orbits in \(\mathcal{H}\) except
      the orbits of \(i\) and \(\rho\).</i>
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>Remark. </strong>The proof is based on convex analysis results.
      Interestingly, there is another way from Riemann surface based on
      Riemann-Roch theorem. We need a corollary from Riemann-Roch that \(\deg
      K_X = 2 g - 2\). We can view modular forms as meromorphic differentail
      on modular curves, then calculate the order of elliptic points and cusp
      points, we will get the valence formula.
    </p>
  </body>

<!-- prettier-ignore-end -->
