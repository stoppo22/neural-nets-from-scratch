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
