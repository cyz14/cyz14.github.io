---
layout: post
title: Normalization
date: 2026-12-09 20:00:00 +0800
description: Algebraic Curves, Chapter 1.7-2
tags: Riemann
categories: math
---

<!-- Preserve exported HTML and LaTeX: Markdown formatting can rewrite math operators. -->

<!-- prettier-ignore-start -->

<body>
    <table class="title-block" style="margin-bottom: 2em">
      <tr>
        <td><table class="title-block" style="margin-top: 0.5em; margin-bottom: 0.5em">
          <tr>
            <td><font style="font-size: 168.2%"><strong>Algebraic Curves</strong></font></td>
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
                        <class style="font-variant: small-caps">by P.
                        格列菲斯</class>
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
    <h1 id="auto-1">1<span style="margin-left: 1em"></span>基本概念<span style="margin-left: 1em"></span></h1>
    <h2 id="auto-2">7<span style="margin-left: 1em"></span>复流形<span style="margin-left: 1em"></span></h2>
    <p style="margin-top: 1em">
      <strong>定义 <class style="font-style: normal">7.1</class>. </strong><i>设
      \(U \subset \mathbb{C}^n\)
      是一个开集。复函数
      \(f : U \rightarrow \mathbb{C}^n\)
      称为是全纯的，如果对任意的</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle z_0 = (z_0^1, \ldots, z_0^n) \in U,\)
      </center></i>
    </p>
    <p>
      <i>存在 \(\varepsilon >
      0\)，使得在多圆盘</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle P (z_0, \varepsilon) = \{ z = (z^1, \ldots, z^n ) | |
        z^i - z^i_0 | <
\varepsilon, i = 1, \ldots, n \} \subset U\)
      </center></i>
    </p>
    <p>
      <i>之上都可以展开成收敛的\(n\)元幂级数</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle f (z) = \sum_{i_1, \ldots, i_n \geq 0} a_{i_1 \ldots
        i_n} (z^1 - z_0^1)^{i_1}
\ldots (z^n - z_0^n)^{i_n} .\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>在 \(U\)
      上全纯的函数的集合记为
      \(\mathcal{O} (U)\).</i>
    </p>
    <p style="margin-top: 1em">
      <strong>定义 <class style="font-style: normal">7.2</class>. </strong><i>设
      \(U \subset \mathbb{C}^n\)和 \(V \subset \mathbb{C}^m\)
      分别是 \(\mathbb{C}^n\) 和 \(\mathbb{C}^m\)
      中的开集。映射 \(f : U
      \rightarrow V\)
      称为是全纯的，如果</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle f (z) = (f^1 (z), \ldots, f^m (z))\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>的每一个分量都是全纯函数。映射
      \(f : U \rightarrow V\)
      称为是双全纯的，如果
      \(m = n\), \(f\)
      是单、满全纯映射，并且
      \(f^{- 1} : V \rightarrow U\)
      也是全纯的。</i>
    </p>
    <p style="margin-top: 1em">
      <strong>定义 <class style="font-style: normal">7.3</class>.
      </strong><i>一个复流形\(X\)是一个连通的Hausdorff空间，连同它的一个开覆盖
      \(\{ U_{\alpha} \}\) 和一族映射</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle z_{\alpha} : U_{\alpha} \rightarrow \mathbb{C}^n,
        \forall \alpha\)
      </center></i>
    </p>
    <p>
      <i>满足以下条件</i>
    </p>
    <div style="margin-bottom: 1em">
      <i><ol>
        <li>
          <p>
            \(z_{\alpha}\) 是从 \(U_{\alpha}\) 到
            \(\mathbb{C}^n\)
            的一个开集的同胚；
          </p>
        </li>
        <li>
          <p>
            只要 \(U_{\alpha} \cap U_{\beta} \neq
            \varnothing\)，那么
          </p>
          <center>
            \(\displaystyle z_{\beta} \circ z_{\alpha}^{- 1} : z_{\alpha}
            (U_{\alpha} \cap U_{\beta})
\rightarrow z_{\beta} (U_{\alpha} \cap
            U_{\beta})\)
          </center>
          <p>
            就是双全纯的。这时
            \((U_{\alpha},
            z_{\alpha})\)称为局部全纯坐标，\(\{
            (U_{\alpha}, z_{\alpha})
            \}\)称为全纯坐标覆盖。
          </p>
        </li>
      </ol></i>
    </div>
    <p style="margin-top: 1em">
      <strong>定义 <class style="font-style: normal">7.4</class>. </strong><i>\(X,
      Y\)是两个复流形, \(\{ (U_{\alpha},
      z_{\alpha}) \}\)和 \(\{ (V_i, w_i)
      \}\)分别是它们的全纯坐标覆盖。一个连续映射</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle f : X \rightarrow Y\)
      </center></i>
    </p>
    <p>
      <i>称为是全纯的，如果它的局部坐标表示</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle w_i \circ f \circ z_{\alpha}^{- 1}\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>都是全纯的。</i>
    </p>
    <p>
      如果 \(f\)
      是单、满全纯映射并且逆映射
      \(f^{- 1}\)
      也是全纯的，则称 \(f\)
      为双全纯映射。如果\(X\)和
      \(Y\)之间存在双全纯映射，则称\(X\)和\(Y\)是同构的复流形。\(X\)到自身的双全纯映射称为是\(X\)的自同构。\(X\)的自同构的集合记为
      \(\operatorname{Aut}
      (X)\)，它对于复合运算成为一个群，称为是\(X\)的自同构群。
    </p>
    <p style="margin-top: 1em; margin-bottom: 1em">
      <strong>例.
      </strong>Riemann面都是复流形(n=1的情形)。
    </p>
    <p style="margin-top: 1em">
      <strong>例. </strong>设 \(C_1, \ldots,
      C_n\)是Riemann面，则
    </p>
    <center>
      \(\displaystyle C_1 \times C_2 \times \cdots \times C_n\)
    </center>
    <p style="margin-bottom: 1em">
      是复流形。
    </p>
    <p style="margin-top: 1em">
      <strong>例. </strong>设 \(w_1, \ldots, w_{2 n}\)是 \(2
      n\)个实线性无关的复向量。
    </p>
    <center>
      \(\displaystyle \Lambda = \{ m_1 w_1 + \cdots + m_{2 n} w_{2 n} |m_i \in
      \mathbb{Z}^n, i = 1,
\ldots, 2 n \}\)
    </center>
    <p>
      称为是\(\mathbb{C}^n\)中的一个格。容易看出商空间
    </p>
    <center>
      \(\displaystyle \mathbb{C}^n / \Lambda\)
    </center>
    <p style="margin-bottom: 1em">
      是一个复流形。
    </p>
    <p style="margin-top: 1em">
      <strong>例. </strong>在\(\mathbb{C}^{n + 1} \backslash \{ O
      \}\)中定义一个关系"\(\sim\)":
    </p>
    <center>
      \(\displaystyle \begin{array}{rl}
  (\xi^0, \ldots, \xi^n) \sim (\eta^0,
      \ldots, \eta^n) & :\\
  \Leftrightarrow & 存在 \lambda \in \mathbb{C},
      \lambda \neq 0, 使得\\
  & \xi^j = \lambda \eta^j \quad (j = 0,
      \ldots, n)
\end{array}\)
    </center>
    <p style="margin-bottom: 1em">
      容易验证，这是等价关系。按这等价关系，把
      \(\mathbb{C}^{n + 1} \backslash \{ O
      \}\)分成等价类。 \((\xi^0, \ldots,
      \xi^n)\)所在的等价类记为\([\xi^0,
      \ldots,
      \xi^n]\)，得到的商空间记为
      \(P^n
      \mathbb{C}\)，称为是\(n\)维射影空间。射影空间
      \(P^n
      \mathbb{C}\)是一个复流形。
    </p>
    <p>
      特别地，\(n =
      1\)时，复射影直线\(P^1
      \mathbb{C}\)与扩充的复平面以及Riemann球面\(S\)都是同构的，它们可以看作同一对象。\(n
      = 2\)时，\(P^2
      \mathbb{C}\)是复射影平面。我们讨论的主要对象，就是\(P^2
      \mathbb{C}\)上的代数曲线。
    </p>
    <p>
      \(P^2
      \mathbb{C}\)的实维数大于3，所以无法在正常的Euclid空间\(\mathbb{R}^3\)中作出几何表示。通常采用一些办法给出示意性的表示，主要的想法是用实射影平面\(P^2
      \mathbb{R}\)作为\(P^2
      \mathbb{C}\)的示意。\(P^2
      \mathbb{R}\)可以视为二维球面\(S^2\)迭合对径点而成的，\(P^2
      \mathbb{R}\)上的曲线可以视为\(S^2\)上关于球心对称的曲线。另一方法，是沿适当的大圆把表示\(P^2
      \mathbb{R}\)的\(S^2\)剖开摊成平面，而把\(S^2\)在第一卦限内的部分画成平面\(\mathbb{R}^2\)上的一个三角形。或者说选择\(\mathbb{R}^2\)上仿射独立的三个点\(a_0,
      a_1,
      a_2\)，过它们作一个三角形，以重心坐标为
    </p>
    <center>
      \(\displaystyle \frac{\xi^0}{\xi^0 + \xi^1 + \xi^2}, \frac{\xi^1}{\xi^0
      + \xi^1 + \xi^2},
\frac{\xi^2}{\xi^0 + \xi^1 + \xi^2}\)
    </center>
    <p>
      的点表示\(P^2
      \mathbb{C}\)上的点\([\xi^0, \xi^1,
      \xi^2]\)（这相当于将表示\(P^2
      \mathbb{C}\)的\(S^2\)沿大圆\(\xi^0 + \xi^1 +
      \xi^2 =
      0\)剖开，然后摊成平面）。
    </p>
    <p style="margin-top: 1em">
      <strong>定义 <class style="font-style: normal">7.5</class>.
      </strong><i>可逆线性映射(用矩阵表示)</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle T : \mathbb{C}^{n + 1} \rightarrow \mathbb{C}^{n +
        1}\)
      </center></i>
    </p>
    <p>
      <i>诱导出\(P^n \mathbb{C}\)到\(P^n
      \mathbb{C}\)的一个可逆映射（仍记为\(T\)）</i>
    </p>
    <p>
      <i><center>
        \(\displaystyle T : P^n \mathbb{C} \rightarrow P^n \mathbb{C}\)
      </center></i>
    </p>
    <p style="margin-bottom: 1em">
      <i>显然，\(T \in \operatorname{Aut} (P^n
      \mathbb{C})\)，称为线性自同构。\(P^n
      \mathbb{C}\)的线性自同构的集合，是\(\operatorname{Aut}
      (P^n \mathbb{C})\)的一个子群。</i>
    </p>
    <p style="margin-top: 1em">
      <strong>例. </strong>
    </p>
    <p style="margin-bottom: 1em">
      <center>
        \(\displaystyle \operatorname{Aut} (P^1 \mathbb{C}) = \left\{ z
        \mapsto \frac{a z + b}{c z +
d}, a d - b c \neq 0 \right\} .\)
      </center>
    </p>
    <h2 id="auto-3">8<span style="margin-left: 1em"></span>代数簇<span style="margin-left: 1em"></span></h2>
    <h2 id="auto-4">9<span style="margin-left: 1em"></span>光滑点、切空间、隐函数定理<span
    style="margin-left: 1em"></span></h2>
    <h2 id="auto-5">10<span style="margin-left: 1em"></span>紧Riemann面到复射影空间的全纯映射<span
    style="margin-left: 1em"></span></h2>
    <p>
      略。
    </p>
    <h1 id="auto-6">2<span style="margin-left: 1em"></span>正则化定理及其应用<span
    style="margin-left: 1em"></span></h1>
    <p>
      因为书里内容太多，所以偷懒问一下ai这本书写这部分的动机。
    </p>
    <p>
      数学书可以从开头和结论往中间看。看开头介绍，看结论，然后再看前面铺垫这么多是为了什么。这一章以两个公式结尾，在做的就是奇点怎么处理，之前我知道，Riemann曲面作为定义域可以把某些多值函数变成单值函数，开头说正则化是给不可约代数曲线一个全纯的参数表示，其定义域是适当的紧Riemann面。所以自然会有这样的问题。
    </p>
    <p>
      我：代数曲线一书中，正则化的目标是把代数曲线的奇点消去(desingularization)，得到一个Riemann曲面到射影平面的映射吗？然后可以得到Riemann-Hurwitz和亏格公式？
    </p>
    <p>
      DeepSeek web:
    </p>
    <p>
      你的理解基本正确，但需要稍作澄清。正则化的核心目标确实是<b>消去奇点</b>，但它得到的并非一个简单的“Riemann曲面到射影平面的映射”，而是一个<b>紧Riemann曲面（即光滑化的曲线）以及一个从该曲面到射影平面（或射影空间）的全纯映射</b>，且这个映射的像就是原来的奇点曲线。基于这个正则化过程，确实可以推导出Riemann-Hurwitz公式和亏格公式。
    </p>
    <h3>正则化的目标：消去奇点</h3>
    <p>
      对于射影平面 \(\mathbb{P}^2\)
      中的一条不可约代数曲线
      \(C\)，如果它带有奇点（如尖点或结点），正则化（也称<b>正规化</b>）的目的就是构造一个新的、没有奇点的紧Riemann曲面
      \(C^{\ast}\)，并建立一个从
      \(C^{\ast}\) 到原曲线 \(C\)
      的映射，该映射在奇点之外是一一对应的。
    </p>
    <p>
      这个构造过程，本质上是在奇点处将曲线不同的分支“分开”，从而得到一个光滑的模型。
    </p>
    <h3>正则化的结果：到射影平面的全纯映射</h3>
    <p>
      正则化的结果通常表述为以下定理：
    </p>
    <p>
      设 \(C \subset \mathbb{P}^2\)
      是一条不可约代数曲线，那么存在一个紧Riemann曲面
      \(M\) 和一个全纯映射 \(\sigma
      : M \to \mathbb{P}^2\)，满足： 1.
      像为原曲线：\(\sigma (M) =
      C\)。 2.
      在奇点外是双射：\(\sigma\)
      在 \(M \setminus \sigma^{- 1} (\text{Sing} (C))\) 到 \(C
      \setminus \text{Sing} (C)\)
      的映射是一一对应的（即双射）。
    </p>
    <p>
      这个Riemann曲面
      \(M\)（也常记作 \(C^{\ast}\) 或
      \(\tilde{C}\)）就被称为曲线
      \(C\)
      的正规化。因此，你得到的不是一个简单的映射，而是一个“光滑化的曲线+到原空间的嵌入映射”的组合。
    </p>
    <h3>Riemann-Hurwitz公式与亏格公式</h3>
    <p>
      正则化之所以重要，是因为它使得我们能够对原来带有奇点的曲线使用强大的Riemann曲面工具。Riemann-Hurwitz公式正是其中关键的一环。
    </p>
    <p>
      对于紧Riemann曲面之间的一个非常值全纯映射
      \(f : S \to T\)，其公式为：
    </p>
    <center>
      \(\displaystyle 2 g (S) - 2 = (\deg f)  (2 g (T) - 2) + \deg R_f\)
    </center>
    <p>
      其中 \(g (S)\) 和 \(g (T)\)
      分别是曲面 \(S\) 和 \(T\)
      的亏格，\(\deg f\)
      是映射的度数，\(R_f\)
      是分歧除子，其度数为
      \(\sum_{p \in S} (e_p - 1)\)，\(e_p\)
      是映射在点 \(p\)
      的分歧指数。
    </p>
    <p>
      在代数曲线的语境下，这个公式被用来计算曲线的几何亏格。一种标准手法是构造一个复合映射：
    </p>
    <center>
      \(\displaystyle S \xrightarrow{\phi} C \xrightarrow{\pi} \mathbb{P}^1\)
    </center>
    <p>
      这里，\(\phi\) 是曲线 \(C\)
      的消解映射（即正则化映射），而
      \(\pi\)
      是一个从射影平面中的点
      \(z\)（\(z \not\in
      C\)）出发的中心投影。这样，\(f
      = \pi \circ \phi\)
      就成为了一个从光滑曲线
      \(S\) 到射影直线
      \(\mathbb{P}^1\)（亏格为0）的分歧覆盖。
    </p>
    <p>
      将 \(g (\mathbb{P}^1) = 0\)
      代入Riemann-Hurwitz公式，即可解出光滑曲线
      \(S\) 的亏格：
    </p>
    <center>
      \(\displaystyle g (S) = \frac{1}{2} \deg R_f - \deg f + 1\)
    </center>
    <p>
      这里的 \(g (S)\)
      正是原奇点曲线 \(C\)
      的几何亏格（定义为它的正规化的亏格）。公式中的
      \(\deg f\) 和 \(\deg R_f\)
      则可以通过曲线 \(C\)
      的方程和投影的几何性质计算得出。
    </p>
    <p>
      对于光滑的平面曲线，还有一个更直接的亏格公式（Plücker公式）：
    </p>
    <center>
      \(\displaystyle g = \frac{(d - 1)  (d - 2)}{2}\)
    </center>
    <p>
      其中 \(d\)
      是曲线的次数。而对于带有奇点的曲线，其几何亏格会低于这个值，因为每个奇点都会“消耗”掉一部分亏格，Riemann-Hurwitz公式正是精确量化这一过程的工具。
    </p>
  </body>

<!-- prettier-ignore-end -->
