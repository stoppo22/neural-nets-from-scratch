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

## 2026-12-23 to 2026-12-25 — Session 4: chain rule and backpropagation by hand

**What I did**
- No new code: everything on paper, then checked with `slope` and `gradient` from session 3.
- One forward pass and one backward pass on a tiny network: 2 pixels, 2 hidden neurons, 3 classes, 15 parameters. The slopes match `gradient` up to rounding.

**What I understood**
- The slope at a point is the derivative there: how much the output moves, divided by how much the input moves, for a very small move. For x² it is 2x.
- Chain rule: along one path the slopes are multiplied, because each piece receives a move already scaled by the piece before it. For (3x + 1)² at x = 1: 3 · 8 = 24.
- If a value reaches the loss through several paths, the slopes of the paths are added.
- ReLU has slope 1 for a positive score and 0 for a negative one. With slope 0 the weights entering that neuron are not corrected for that image.
- A neuron can be off for one image and on for another. It is dead only if its sum is negative for every image: then its weights never move again.
- Softmax and cross-entropy together: the slope of the loss with respect to the scores is `p - answer`, probabilities minus the one-hot correct answer.
- A training step has three parts:
  - forward: computes the values, up to the loss (how wrong is the network?);
  - backward: computes the slopes (how much does each weight matter?);
  - update: `w = w - lr * slope`.
- Rules for the backward pass:
  - weight: value entering the weight · slope of the score it reaches;
  - bias: same as a weight whose input is always 1;
  - hidden neuron: sum over the classes of weight · slope of that score.
- The backward pass starts from the loss because every slope needs the ones closer to the loss.
- One backward pass gives one small step, not the final weights. Then everything is computed again, because the slopes have changed.
- `gradient` runs the network twice per parameter. Backpropagation finds all the slopes with one forward and one backward pass.

**The network I solved by hand**

x = [0.2, 1], all biases 0, correct class 1.

| | values |
|---|---|
| hidden neurons | A = 3, B = 0 (its sum is -1.8) |
| scores | -1.2, 2.1, 0.6 |
| probabilities | 0.029, 0.794, 0.177 |
| loss | 0.231 |

| parameters | slopes |
|---|---|
| scores, and biases of the classes | 0.029, -0.206, 0.177 |
| weights from A to the classes | 0.088, -0.619, 0.531 |
| weights from the pixels to A | -0.024, -0.121 |
| bias of A | -0.121 |
| everything entering or leaving B | 0 |

**Where I got stuck (and what unblocked me)**
- Direction of the update: twice I read a negative slope as "decrease". The sign says what the loss does when the weight goes up. Negative means the loss goes down, so the weight must go up.
- I kept multiplying through a ReLU with a negative score as if its slope were 1. Following the numbers (-2 to -1.97, both become 0) showed that nothing passes.
- I did not see why a neuron's output is multiplied by different numbers. A neuron sends the same value to every class; the weight on each line says how much it counts for that class.
- I thought the weights had to "know" the classes. They start random, and training corrects them using the right answers we provide.

**Open questions**
- I still tend to say that the forward pass computes the slopes. It computes the values; the slopes come from the backward pass.
- How do these rules become matrix code? (Session 5.)

## 2026-12-25 to 2026-12-26 — Session 5: backpropagation in NumPy

**What I built**
- `stage1/s5_backprop.py`, checked with 15 tests in `test_s5.py`. Every piece of the network is a class with a `forward` and a `backward`:
  - `Square`: warm-up on x², one number.
  - `ReLU`: lets a slope through if the score was positive, blocks it if it was negative.
  - `SoftmaxCrossEntropy`: scores to probabilities to mean loss; backward is `(P - answer) / number of images`.
  - `Linear`: one layer of weights. Backward saves `dW` and `db`, and returns the slope of its input.
  - `Network`: the four pieces in a row, forward in order and backward in reverse.
- I got the skeleton of `Network` and of part of `Linear`, and filled it in.

**Result**
- On the network of session 4 the code gives the numbers I found on paper: loss 0.231 and the same slopes for all 15 parameters.
- One update with learning rate 1 takes the loss from 0.231 to 0.005.

**What I understood**
- Three different things: **weights** are what the network learns, **values** are what flows forward for one image, **slopes** say how much the loss moves if one of those numbers moves.
- `forward` saves its input in `self`, because `backward` needs it. Calling `backward` first cannot work.
- Every `backward` does the same thing: take the slope that arrives from the right, multiply by its own slope, pass it to the left.
- ReLU: the score of the forward pass decides if the door is open, and it is the same door on the way back. A negative slope arriving from the right does not close it.
- Cross-entropy is the loss from session 3: `-log` of the probability of the correct class. The slope of the correct class is always negative, so its score goes up.
- The slopes are divided by the number of images because the loss is a mean.
- `Linear`, with Z = X @ W + b:
  - `dW = X.T @ dZ`: pixel times slope of the neuron it reaches, summed over the images. Same shape as W, however many images there are.
  - `db = dZ.sum(axis=0)`: the bias is only added, so its own slope is 1.
  - `dX = dZ @ W.T`: one input reaches several neurons, so its paths are summed.
- Shapes: Z is (images, neurons), W and dW are (pixels, neurons).
- Classes: `__init__` runs once, when the object is created; `self.x` is the memory of that object; two objects of the same class do not share it. It was my first time working with classes.

**Where I got stuck (and what unblocked me)**
- I thought `backward` had to return one number. It returns an array, one slope per neuron.
- In ReLU I multiplied by the score instead of by 1 or 0, and used `if` on a whole array. `dH * (Z > 0)` does it for all the neurons.
- `dZ[y]` takes whole rows. One cell needs row and column: `dZ[i, y[i]]`.
- I wrote `X @ dZ` without the transpose. Checking that `dW` has the shape of `W` finds the mistake.
- I confused creating a piece, `ReLU()`, with using the function `relu`.
- Weights, values and slopes were mixed up in my head until I saw them in one drawing, with a full step: value 30, slope 10, weight from 3 to 2.9, value 29.

**Open questions**
- Can I write `ReLU` and `Linear` from an empty file, without help? (Start of session 6.)
- The tests only cover two small examples. How do I check that every slope is right on any network? (Gradient check, session 6.)


## 2026-12-27 to 2026-12-28 — Session 6: gradient check

**What I built**
- `stage1/src/s6_rewrite.py`: `ReLU` and `Linear` again, from an empty file. `ReLU` and the forward of `Linear` without help. For the backward of `Linear` I needed the explanation again.
- `stage1/src/s6_gradcheck.py`, checked with the tests in `test_s6.py`:
  - `relative_error(a, b)`: biggest difference divided by biggest number. Close to 0 means the two arrays agree.
  - `numeric_slopes(net, w, X, y)`: the slope of every weight by brute force. Move one weight by a tiny `h` to the right and to the left, run `forward` twice, put the weight back.
  - `gradient_check(net, X, y)`: compares the slopes of `backward` with the brute-force ones, for `W` and `b` of both layers, and returns the worst error.
- Split `stage1` into `src` (code) and `tests`, with a `pytest.ini` so that pytest finds the code.

**Result**
- My backward from session 5 is right: the relative error is about 1e-10 on the network from paper and on three random networks.
- The check also finds mistakes made on purpose: a wrong sign gives 2, a ReLU that never closes gives 0.38.

**What I understood**
- A wrong backward gives no Python error. The network just learns badly, so I need a check before training.
- Brute force only uses `forward`, so a mistake in `backward` cannot fool it.
- Why the slope of a weight is pixel times slope of the neuron: the pixel says how much the neuron moves when the weight moves, the slope says how much the loss moves for each unit of the neuron.
- A pixel reaches several neurons: multiply along each path, then add the paths.
- `w` is the same array that the network uses, so changing `w[pos]` changes the network. If I don't put the old value back, the other slopes are computed on a different network.
- The check returns the biggest of the four errors, because one wrong array is enough to break training.
- Brute force needs 2 forward passes per weight: 200,000 for 100,000 weights. Backpropagation needs one forward and one backward for all of them. So: brute force to check, backpropagation to train.

**Where I got stuck (and what unblocked me)**
- I could compute `dW` but did not know why I was multiplying. Two arrows unblocked me: weight → neuron → loss.
- I did not see the point of `relative_error` until I saw what `a` and `b` are: the same slopes, computed in two ways.
- `max()` of Python fails on a matrix. `.max()` of NumPy works with any shape.
- `numeric_slopes` looked hard until I compared it with `slope` from session 3: `x` is `w[pos]`, `f` is `net.forward(X, y)`.
- I had forgotten what `forward`, `backward` and `linear2` do inside `Network`. A drawing of the four pieces in a row brought it back.

**Open questions**
- Can I write the backward of `Linear` without any help?
- Does the network learn on real images? (MNIST, session 7.)

## 2026-12-28 — Session 7: training on MNIST

**What I built**
- `Linear.forward` without Python loops: `X @ W + b`. Before, 64 images took about one second.
- `stage1/src/s7_mnist.py`, checked with the 12 tests in `test_s7.py`:
  - `prepare(images)`: from (n, 28, 28) with numbers 0-255 to (n, 784) with numbers 0-1.
  - `accuracy(P, y)`: fraction of images where the biggest probability is the right digit.
  - `make_network(rng)`: 784 → 128 → 10, small random weights, biases at zero.
  - `train_step(net, X, y, lr)`: forward, backward, move all weights and biases.
  - `train_epoch(net, X, y, lr, batch_size, rng)`: one pass over all the images, shuffled, 64 at a time.
- `stage1/src/s7_train.py`: 10 epochs on 60,000 images, then the plot in `stage1/figures/s7_training.png`.
- A README with the result, the network and how to run it.

**Result**
- **97.26% on the 10,000 test images** (learning rate 0.1, batch size 64, seed 0). That is 274 mistakes.
- Before training: 9.9%, like guessing. After the first epoch: 92.36%.
- Training loss: 2.30 at the start, 0.547 in epoch 1, 0.067 in epoch 10.

**What I understood**
- The slope of an input of a layer: weight times slope of each neuron it reaches, then add. This is what `backward` returns, and the first layer needs it.
- Weights start random because equal neurons would stay equal. They start small so that the first loss is 2.30: with big weights the network is 99% sure of random answers and the loss is 112.
- Biases can start at zero: the weights already make the neurons different.
- `W - lr * dW` moves every weight at once, each one by its own slope.
- A batch is the group of images I look at before one correction. An epoch is one pass over all the images.
- Training and testing are two moments. `train_epoch` changes the weights, the test only gives a grade.

**Where I got stuck (and what unblocked me)**
- I did not remember `Linear.backward`. One weight and two images, with numbers, brought back `dW` and `db`.
- The batch slice: I wrote `order[start:batch_size] + start`. A table with 6 images showed that the end of the slice has to move too.
- `X[idx]` with a list takes whole rows. I needed the example on a small array first.
- I used `y_train` to grade the test images. The shapes in the error, (10000,) and (60000,), showed the mistake.
- `accuracies.append(accuracies)` put the list inside itself and the plot never finished.

**Open questions**
- What happens with other learning rates?
- Would the network do as well with only 1,000 training images? (Session 8.)
