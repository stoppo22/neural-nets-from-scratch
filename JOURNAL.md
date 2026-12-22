# Journal

## 2026-12-21 — Session 1: NumPy basics

**What I built**
- Project setup: private GitHub repo, `.gitignore` (Python template + `data/`), virtual environment (`.venv`) with numpy and pytest.
- `stage1/s1_numpy.py`, all written by hand and checked with 16 tests in `test_s1.py`:
  - `matvec(A, x)`: matrix times vector with two `for` loops, no `@`.
  - `matmul(A, B)`: matrix times matrix, built by calling `matvec` on each column of B and transposing the result.
  - `add_bias(X, b)`: adds a vector to every row of a matrix, with two loops and no broadcasting.
  - `dense(X, W, b)`: one dense layer of a neural network, `add_bias(matmul(X, W), b)`.

**What I understood**
- `shape` is always (rows, columns). A vector with shape (3,) has one dimension: it is neither a row nor a column.
- `[10, 20]` has shape (2,), `[[10, 20]]` has shape (1, 2) (row vector), `[[10], [20]]` has shape (2, 1) (column vector).
- `A @ x`: each entry of the result is the dot product of one row of A with x. Formula: (A·x)ᵢ = Σⱼ Aᵢⱼ · xⱼ.
- Reading formulas: subscripts are just indices (Aᵢⱼ = `A[i, j]`), and Σⱼ is just a `for` loop over j that accumulates a sum.
- `A @ B`: entry (i, k) is row i of A times column k of B. Column k of A @ B is `matvec(A, B[:, k])`. Shapes: (m, n) @ (n, p) → (m, p); the inner numbers must match.
- NumPy indexing: `B[i, j]` is row i, column j; `B[:, k]` is the whole column k; `B[i, :]` is the whole row i. Plain Python lists only support `L[i][j]` and have no direct way to take a column.
- Transpose `.T`: rows become columns, shape (m, n) → (n, m).
- Broadcasting: write both shapes aligned to the right; each pair must be equal or one of them must be 1 (a missing number counts as 1). (2, 2) + (2,) works and adds the vector to every row; (2, 3) + (2,) fails because 3 ≠ 2.
- A neuron has fixed weights (one per pixel) and a bias inside it. It outputs one number: pixels times weights, summed, plus the bias. That number is a score of how much the image matches what the neuron looks for.
- A dense layer: X has one image per row, W has one neuron per column, b has one bias per neuron. The output has shape (images, neurons). "Dense" means every neuron is connected to every pixel.
- Images are flattened into a vector before a dense layer, so the layer only knows pixel positions, not which pixels are neighbours. That is why convolution exists (stage 2).

**Where I got stuck (and what unblocked me)**
- In exercise 1 I printed the values I computed by hand instead of letting NumPy compute them, and my hand result for `A @ x` was wrong ([3, 14] instead of [5, 11]). Lesson: paper is my calculation, code is NumPy's, then compare.
- `matvec`: I first forgot to sum the products, then mixed up the variable names and the indices i and j. Lesson: re-run the tests after every change, and use the same letters as the formula.
- `matmul` with three loops: I did not understand which index goes where. Building it from `matvec`, one column at a time, made it clear.
- New syntax (`B[:, k]`, `B[i, j]`) blocked me for a long time until it was explained on its own.
- Broadcasting: "aligned to the right" only made sense with a non-square example like (5, 3) + (3,).
- I thought neurons "output weights". They don't: the weights are inside the neuron, the output is a score.

**Open questions**
- How are the right weights found? (Training, from session 3.)
- What is the extra step between two dense layers? (Session 2.)

## 2026-12-22 — Session 2: neuron, ReLU, softmax

**What I built**
- `stage1/s2_neuron.py`, checked with 12 tests in `test_s2.py`:
  - `neuron(x, w, b)`: weighted sum of the pixels, plus the bias once, then ReLU. Returns one number.
  - `relu(Z)`: turns every negative number into 0, with `np.maximum`.
  - `softmax_vector(z)`: turns the scores of one image into probabilities. It subtracts the biggest score first, so the exponentials never overflow.
  - `softmax(Z)`: the same for many images, one row at a time.
  - `forward(X, W1, b1, W2, b2)`: the whole network, dense → ReLU → dense → softmax.
  - `predict(P)`: for each image, the index of the most likely class, with `np.argmax`.
- `stage1/s2_demo.py`: a tiny network with weights chosen by hand. It looks at 2-pixel images and answers "is there exactly one line?". Result: `[0 1 1 0]`, all four correct.

**What I understood**
- A neuron has one weight per input and one bias. It gives one number for the whole image.
- X has one image per row, W has one neuron per column, because `@` multiplies rows of the first matrix by columns of the second.
- The first (hidden) layer looks at the pixels. Its output H has one number per hidden neuron: how much that neuron found the pattern it looks for. The second layer looks at H, not at the pixels.
- Shapes for 100 MNIST images and 16 hidden neurons: X (100, 784), W1 (784, 16), H (100, 16), W2 (16, 10), P (100, 10).
- Without ReLU, two dense layers are equivalent to a single one. With ReLU, a pattern that was not found counts as 0.
- Experiment: I removed ReLU from the demo and the network got the empty image wrong. The second hidden neuron was -1 there, and subtracting it twice added 2 points to "line".
- Softmax: exponential of every score, divided by the sum of the exponentials. The exponential makes everything positive. Only the differences between scores matter: `[5, 3]` and `[105, 103]` give the same probabilities.
- Parameters are all the weights and biases. A 784-16-10 network has 12544 + 16 + 160 + 10 = 12730.

**Where I got stuck (and what unblocked me)**
- I computed one number per pixel instead of one per neuron, adding the bias to every product. Lesson: sum first, then add the bias once.
- I counted 10 weights and 1 bias for 10 neurons on 784 pixels. Writing out two small neurons side by side made the count clear.
- I did not see why ReLU was needed until I removed it and watched one answer break.
- I wrote W2 as (784, 10). The shapes corrected me: `H @ W2` needs W2 to have 16 rows.
- Bugs: `x.shape[1]` on a 1D vector, using `H` before creating it, and the typo `np.arrary`. Lesson: run the tests before saying "done", and read the error from the bottom.

**Open questions**
- How do we measure how wrong the network is? (Loss, session 3.)
- How does training find the 12730 numbers? (Gradient descent, from session 3.)
