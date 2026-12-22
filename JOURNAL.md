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

## 2026-12-22 — Session 3: loss, slope, gradient descent

**What I built**
- `stage1/s3_loss.py`, checked with 12 tests in `test_s3.py`:
  - `loss_one(p, y)`: loss of one image, -ln of the probability given to the correct class.
  - `loss(P, y)`: the mean loss over all the images, one number.
  - `slope(f, x)`: approximate derivative, `(f(x+h) - f(x-h)) / (2h)`.
  - `descend(f, x, lr, steps)`: gradient descent on one number.
  - `gradient(f, w)`: one slope per number in the vector `w`, moving one at a time.
- `stage1/s3_train.py`: my first trained network. Same 2-pixel "is there a line?" task as session 2, but the 12 weights start random and the network finds them. Loss from 0.712 to 0.005 in 500 steps, predictions from `[1 1 1 1]` to `[0 1 1 0]`, all correct.

**What I understood**
- The loss looks at the probability of the correct class, not at the biggest one. It goes from 0 (perfect) to infinity. The biggest probability only decides what `predict` answers.
- With fixed weights the loss is a number. If the weights can change, it is a function: weights go in, mean loss comes out. The images X and the answers y stay fixed.
- A positive slope means f goes up when x goes up, a negative one means it goes down. So I always move against the slope: `x = x - lr * slope`.
- The gradient is the list of all the slopes, one per parameter (weights and biases), not one per pixel. Each one is a partial derivative: move one parameter, keep the others still.
- A function can be passed as an argument, without parentheses: `slope(square, 3)`.
- The numerical gradient runs the network twice per parameter. With 12730 parameters that is 25460 runs for a single step, far too slow. This is why backpropagation exists.

**Experiments**

| change | final loss | predictions | what happened |
|---|---|---|---|
| lr = 0.5, seed 0 | 0.005 | `[0 1 1 0]` | works |
| lr = 0.01 | 0.660 | `[1 1 0 0]` | right direction, far too slow |
| lr = 20 | 5.422 | `[1 1 1 1]` | jumps over the bottom, gets much worse |
| lr = 0.5, seed 3 | 0.478 | `[0 1 0 0]` | stuck: one hidden neuron is dead |

- The seed decides the random starting weights, so where the descent begins.
- Dead neuron: its score is negative for every image, so ReLU always gives 0. Moving its weights a little changes nothing, the slope is 0 and it stops learning. Fixes: more hidden neurons, Leaky ReLU, a learning rate that is not too big.

**Where I got stuck (and what unblocked me)**
- I did not know what `f` was in `slope(f, x)`. It is just a parameter that holds a function.
- Gradient and partial derivatives were confusing on the network. The tiny function `3a - 2b` made them clear: move only a, see how much f changes, then only b.
- `descend` always did the same step, because I saved the result in `new` and never updated `x`.
- `gradient` always gave 0, because `right = left = w.copy()` makes one copy with two names. I also wrote `/2*h` instead of `/(2*h)`.

**Open questions**
- Dead neurons are still a bit unclear to me.
- How can all the slopes be found with one pass forward and one backward? (Backpropagation, session 4.)
