# Artificial neural networks
## ANN = network of neurons

1. A neuron is not just linear, it is : 
```
z = w·x + b        (linear part)
a = activation(z)  (non-linear part)
```
* A neuron is a linear transformation followed by a non-linear activation, not just a linear model.

2. Network combines neurons and learns parameters, ANN is a composition of multiple neurons arranged in layers, jointly learning parameters (weights + biases) to approximate complex functions.

3. Neural network is parametric, Neural networks are parametric models because they learn a fixed number of parameters (weights & biases), regardless of dataset size.

4. McCulloch-Pitts neuron (1943), Binary input, threshold-based output.  
Expert-level explanation:  
Inputs: {0,1}  
Weights:  
+1 → excitatory  
-1 → inhibitory  
Output:  
`y = 1 if (w·x ≥ threshold) else 0` : A hard-threshold classifier 

$$
\sum x_i w_i \ge \theta
$$


*  AND / OR gates insight  

| Gate | Behavior        |  
|:----:|:----------------|  
| AND  | Threshold = 2  |  
| OR   | Threshold = 1  |  

* Logical reasoning can be modeled using weighted sums  
5. Hebbian Learning, “Neurons that fire together, wire together”  
Instead of fixed weights:  
`if neuron_i and neuron_j activate together:
    increase connection weight`

| Concept          | Type           |
|------------------|---------------|
| McCulloch-Pitts  | Neuron model  |
| Hebbian learning | Training rule |

6. Perceptron (1958), Perceptron is the first trainable linear classifier, built on McCulloch-Pitts neuron + learning rule.  

| Feature  | McCulloch | Perceptron |
| -------- | --------- | ---------- |
| Weights  | Fixed     | Learned ✅  |
| Output   | Threshold | Threshold  |
| Learning | No        | Yes ✅      |

Equation: `y = sign(w·x + b)`  

Limitation:  
* can only learn linear boundaries
* cannot solve xor gate  

## Activation: 
Activation = Activation is a function applied to the linear output of a neuron that introduces non-linearity, enabling neural networks to model complex, real-world relationships beyond simple linear mappings.  

Types: 
1. Sigmoid: `σ(z) = 1 / (1 + e⁻ᶻ)`  
Output: (0,1)  
Used for: probability 
 
2. ReLU: `ReLU(z) = max(0, z)`  
negative → 0  
positive → unchanged  
  
3. Tanh: `tanh(z) ∈ (-1, 1)`  


* McCulloch neuron → step activation
* Perceptron → hard threshold
* Logistic regression → sigmoid activation
* Modern NN → ReLU, etc.  

Sigmoid is a type of activation function that maps inputs to a (0,1) range and can be interpreted as a probability when used within a probabilistic framework like logistic regression. However, not all activation functions are probabilistic — most are designed simply to introduce non-linearity. While each neuron performs a linear transformation, the presence of non-linear activation functions between layers makes the overall neural network capable of learning complex, non-linear relationships. This non-linearity is essential for modeling real-world data distributions.  

## Dot-product:  


$r \cdot w = \|r\| \|w\| \cos(\theta)$  
θ = angle between vectors  
cosθ tells alignment  

| Angle | Meaning           | Dot product    |
| ----- | ----------------- | -------------- |
| 0°    | perfectly aligned | large positive |
| 90°   | independent       | 0              |
| 180°  | opposite          | negative       |

ML inutition: Dot product measures how much input features align with learned weights  
We learn weights such that:`w · x + b → produces correct prediction for y`  
Think of:  
x (features) → what the data contains  
w (weights) → what the model believes is important  
Dot product becomes: `score = w₁x₁ + w₂x₂ + ... + wₙxₙ`  
Problem: Loan approval:  
| Feature (x)  | Value | Weight (importance) |
| ------------ | ----- | ------------------- |
| income       | 80K   | +0.8                |
| debt         | 50K   | -0.6                |
| credit score | 720   | +1.2                |

Dot product:`z = 0.8*income - 0.6*debt + 1.2*score`  
Final score:  
high → approve  
low → reject  
**Dot product = decision score generator**  
The dot product measures the alignment between two vectors, but in machine learning it plays a deeper role — it computes a weighted combination of input features based on learned importance. The model learns the weight vector such that the dot product with input features produces a meaningful score, which is then used for prediction. Essentially, the dot product acts as a decision score that determines how strongly an input aligns with a particular output.

## Pre vs Post Inner Product
| Stage                  | What you see                         |
| ---------------------- | ------------------------------------ |
| **Pre Inner Product**  | Raw feature vector                   |
| **Post Inner Product** | Compressed score (after dot product) |

1.  Pre Inner Product Interpretation:  
x = [0, 0, 1]  
w = [0, 0, 1]
You’re looking at:  
Individual features separately  
No interaction yet  
**“Each feature exists independently — no decision has been made yet”**
2. Post Inner Product Interpretation  
Now compute:`z = wᵀ x`
`z = 0*0 + 0*0 + 1*1 = 1`  

| Before      | After          |
| ----------- | -------------- |
| 3 features  | 1 number       |
| raw signals | decision score |

**“We combined all features into a single meaningful score using learned weights”**  

Connecting to your entire pipeline:  
**Pre-inner:** x  
↓  
**Dot product:** z = wᵀx  
↓  
**Post-inner:** z (score)  
↓  
**Activation / Regression**  
↓  
**Prediction**  

* Why Transpose of weight is used while calculayting score?  
The expression $w^T x$ represents the dot product between the weight vector and input vector. The transpose is used purely to satisfy matrix multiplication rules, converting the weight vector into a row vector so it can multiply with the input column vector. Conceptually, this operation computes a weighted sum of features, producing a scalar score that represents how strongly the input aligns with the learned parameters of the model.

* if $x^T w$ is same as $w^T x$ , why use $w^T x$ over the other?  
Firstly, lets establish they are equal: $w^T x$ =w₁x₁ + w₂x₂ + … + wₙxₙ  
$x^T w$=x₁w₁ + x₂w₂ + … + xₙwₙ  
so, they are indeed equal.  

Reason 1 — Convention:  
We treat:  
x → column vector (input)  
w → parameter vector  
So we write: `z = wᵀ x`,  Makes interpretation consistent: “weights acting on input”  

Reason 2 — Extending to matrices:  
Let:  
x = [x₁, x₂]ᵀ   → (2 × 1)  
w = [w₁, w₂]ᵀ   → (2 × 1)  
So:  
wᵀ = [w₁ w₂]  → (1 × 2)  

wᵀx = w₁x₁ + w₂x₂  → scalar ✅  

Now scale to multiple neurons (layer):  
Let’s say 3 neurons in one layer.  
Each neuron has its own weight vector:  
Neuron 1 → w₁ = [a₁, a₂]  
Neuron 2 → w₂ = [b₁, b₂]  
Neuron 3 → w₃ = [c₁, c₂]  
Combine all into one matrix:  
W =  
[ a₁  a₂  
  b₁  b₂  
  c₁  c₂ ]   → (3 × 2)   
Input:  x = [x₁, x₂]ᵀ → (2 × 1)  
Result:  
z =  
[ a₁x₁ + a₂x₂  
  b₁x₁ + b₂x₂  
  c₁x₁ + c₂x₂ ]  
You computed 3 dot products at once  


Reason 3 — Batch Processing
Single input : x = (2 × 1)  
Now suppose you have 3 data points:  
x₁ = [1,2]  
x₂ = [3,4]  
x₃ = [5,6]  

Stack them into a matrix:  
X =  
[ 1   3   5  
  2   4   6 ]   → (2 × 3)  - Each column = one data sample  
Weight matrix:  $W^T$ = (3 × 2)  
Result: (3×2)(2×3) = (3×3)  
Z =  
[ neuron1 outputs for all samples  
  neuron2 outputs  
  neuron3 outputs ]  
**one matrix multiplication to calculate score for 3 data sets**  
✅ Faster  
✅ GPU-friendly  
✅ Scales to millions of samples  

* Linear regression produces the actual predicted value.  
`ŷ = wᵀx + b` This IS the prediction   
“prediction = combination of feature contribution + bias”  
 
| Concept           | Meaning                                 |
| ----------------- | --------------------------------------- |
| Dot product (wᵀx) | score / signal                         |
| Linear regression | interprets this score as actual value ✅ |  

**Linear regression computes a weighted combination of input features using a dot product and then adds a bias term to produce the final predicted value. The dot product itself is an intermediate computation, while the full expression represents the prediction.**  

**Geometric intuition:**  

Without bias:  
ŷ = wᵀx, Line passes through origin,  
if x=0, it makes y=0 without bias  
in real-world data, this assumption is never true.  
Example:  
Salary prediction:  
x = [years_experience]  
If: experience = 0,  
WITHOUT bias: salary = 0
Reality:freshers still get base salary  
**Forcing model through origin = making a strong and usually wrong assumption**  

With bias:  
ŷ = wᵀx + b, Line shifts
**Bias is part of the model definition, not an afterthought.**

**Note:**  
**There are 3 different “bias” concepts**
| Type                                 | Where used             | Meaning                         |
| ------------------------------------ | ---------------------- | ------------------------------- |
| 1. **Bias (model parameter)**        | Linear / Logistic / NN | Constant term $$b$$             |
| 2. **Inductive Bias**                | Learning theory        | Assumptions of the model        |
| 3. **Bias (Bias-Variance tradeoff)** | Evaluation             | Error due to oversimplification |

Inductive bias (assumption: linear)  
        ↓  
Model form: y = wᵀx + b  
        ↓  
Limits what model can learn  
        ↓  
If reality ≠ assumption  
        ↓  
Bias error (underfitting)  


| Concept         | What it is                      |
| --------------- | ------------------------------- |
| Bias term $$b$$ | parameter                       |
| Inductive bias  | assumption                      |
| Bias error      | consequence of wrong assumption |

Example: If a data set is non-linear but model assumes(inductive bias) a linear fitting, since the data is complex, model cannot fit the data effectively, leading to underfitting, This leads to High bias error(underfitting)

**The bias term in linear regression is a parameter that shifts the model’s predictions, whereas inductive bias refers to the assumptions a model makes to generalize from data. Bias in the bias-variance tradeoff is the error that arises when these assumptions are too simplistic. While these concepts are related, they operate at different levels: parameter, model design, and error analysis.**

| Scenario                       | Outcome                       |
| ------------------------------ | ----------------------------- |
| Linear model + linear data     | ✅ Good fit                    |
| Linear model + non-linear data | ❌ Underfitting (high bias)    |
| Complex model + simple data    | ❌ Overfitting (high variance) |

## What is the XOR problem?  
Truth table:  
| x₁ | x₂ | y (XOR) |
| -- | -- | ------- |
| 0  | 0  | 0       |
| 0  | 1  | 1       |
| 1  | 0  | 1       |
| 1  | 1  | 0       |

Visual intuition :  
Plot these points:  
Class 0 → (0,0), (1,1)  
Class 1 → (0,1), (1,0)  
❌ You cannot draw a straight line to separate classes  

Linear models fail here as they fit a straight line decision boundary, hence xor is not linearly separable. This caused AI Winter.  

The CORE PROBLEM:  
Your model: `z = wᵀx`  
* is too simple  
* cannot represent interaction between features 
 
How Polynomial Regression Solves It: Adds non-linear features  
Instead of: `x = [x₁, x₂]`  
Transform to: `x' = [x₁, x₂, x₁x₂]`  
Now model becomes: `y = w₁x₁ + w₂x₂ + w₃(x₁x₂) + b`  

truth table:  
| x₁ | x₂ | x₁x₂ |
| -- | -- | ---- |
| 0  | 0  | 0    |
| 0  | 1  | 0    |
| 1  | 0  | 0    |
| 1  | 1  | 1    |

Only (1,1) activates this feature  - This enables non-linear separation  
Visual interpretation:

Instead of a straight line: You now get: curved decision boundary

**Polynomial regression does NOT change model —
it changes input representation**  

Before: linear model on raw features  
After: linear model on transformed features  
“Linear in parameters, non-linear in features”  

### Connection to Neural Networks:
Polynomial regression:  
Manually creates:  `x₁², x₂², x₁x₂`

Neural networks:  
Automatically learn: complex feature interactions  
✅ Hidden layers = automatic feature engineering


**XOR showed that linear models are not enough, forcing us to introduce non-linearity — either manually (polynomial) or via activations (neural networks)**

The XOR problem demonstrates the limitation of linear models, as it is not linearly separable. Linear regression or perceptrons fail because they can only produce linear decision boundaries. Polynomial regression solves this by introducing non-linear feature transformations such as interaction terms, allowing a linear model in transformed space to represent non-linear relationships. This insight led to the development of neural networks, which automatically learn such non-linear feature interactions.  

 How is polynomial adding feature interaction?  
| Term | Meaning                            |
| ---- | ---------------------------------- |
| x₁²  | non-linear effect of x₁            |
| x₂²  | non-linear effect                  |
| x₁x₂ | **interaction between features** ✅ |  

Polynomial regression introduces feature interactions by explicitly including terms like x1x2x_1x_2x1​x2​, which model how features jointly influence the output rather than acting independently.  

Are polynomial features same as hidden layers?
Not exactly — but VERY closely related idea  
Polynomial features are manual feature engineering,
Hidden layers are learned feature transformations.  

Polynomial Regression:  
You manually define: `x' = [x₁, x₂, x₁², x₂², x₁x₂]`  

Then model: `y = wᵀx'`  
You explicitly tell the model: “These are the interactions to consider”  

Neural Network (Hidden Layer):  

z₁ = W₁x + b₁  
a₁ = activation(z₁)  
z₂ = W₂a₁ + b₂  
The network learns its own transformations  
| Aspect            | Polynomial | Neural Network |
| ----------------- | ---------- | -------------- |
| Feature creation  | Manual ✅   | Learned ✅      |
| Interaction terms | Predefined | Discovered     |
| Flexibility       | Limited    | Very high      |

**Hidden layers are essentially learning polynomial-like transformations automatically**  
Polynomial regression and hidden layers both enable modeling non-linear relationships, but they differ in how features are created — polynomial regression manually constructs interaction terms, whereas neural networks automatically learn complex feature transformations through hidden layers.

**polynomial regression and neural networks are different models
…but they are conceptually related in a very important way.**  
`Polynomial regression = linear model + manually engineered non-linear features`  

`Neural network = model that automatically learns non-linear transformations` 

| Aspect           | Polynomial Regression         | Neural Network |
| ---------------- | ----------------------------- | -------------- |
| Model type       | Linear (on transformed input) | Non-linear     |
| Feature creation | Manual ✅                      | Learned ✅      |
| Flexibility      | Limited                       | Very high      |
| Scalability      | Hard                          | Very good      |

**Neural networks are like generalized polynomial regression**

why a single perceptron cannot solve xor but a 2-layer neural network can?  
Single perceptron cannot define the required boundary, but 2-layer neural network can.  
Why 2-layer neural network works:  
First layer creates intermediate features  
Second layer combines them  

Layer 1 learns something like:  
h₁ = OR(x₁, x₂)  
h₂ = AND(x₁, x₂)  

Then output layer:  
XOR = h₁ AND NOT(h₂)  
Geometric interpretation:  
Layer 1:  
Creates multiple linear boundaries  
Layer 2:  
Combines them → forms non-linear boundary  

**A two-layer network works because it introduces non-linearity and intermediate representations, allowing multiple linear boundaries to combine into a non-linear decision boundary.**  

**A single perceptron fails to solve the XOR problem because it can only learn a linear decision boundary, whereas XOR requires a non-linear separation. A two-layer neural network succeeds by using the first layer to learn intermediate feature representations and the second layer to combine them, effectively constructing a non-linear decision boundary that correctly separates the XOR classes.**  

NOTE: we mentioned we add interactions manually for polynomials, how do we which interactions to add ?  
The choice of which interactions to include is typically guided by domain knowledge, automated feature expansion (e.g., polynomial features), or validation-based model selection. However, this manual process becomes infeasible for high-dimensional data, which motivates the use of models like neural networks that automatically learn feature interactions.

1. WHY do we need Ridge & Lasso?:  
Polynomial regression adds many features:  
Result:  
Model becomes very flexible  
Can fit training data perfectly  
BUT: (curse of dimensionality)  
Learns noise ❌  
Poor generalization ❌  
causes **Overfitting (high variance)**  

2. Core Idea of Regularization:
Penalize large weights to keep model simple  
Instead of only minimizing error: `Loss = Error`  
We modify: `Loss = Error + Penalty`  

3. Ridge Regression (L2 Regularization):  
Formula: `Loss = Σ(y - ŷ)² + λ Σ(wᵢ²)` 
 
| Term      | Meaning                 |
| --------- | ----------------------- |
| Σ(y - ŷ)² | data fitting error      |
| λ Σ(wᵢ²)  | penalty (L2)            |
| λ (alpha) | regularization strength |

What Ridge does: **Penalizes large weights strongly**
  
Effect:  
Pushes weights towards zero  
But never exactly zero  
Intuition: You want model to be smooth → not extreme  

Keeps all features, reduces the impact of unimportant features to near zero but does not completely eliminate them, the imapct is reduced by tuning weights.

4. Lasso Regression (L1 Regularization):  

Formula: `Loss = Σ(y - ŷ)² + λ Σ|wᵢ|`  
What Lasso does: **Penalizes absolute weights**
Effect:  
Some weights become exactly zero   
Performs feature selection  

**Intuition:Model says: “These features are useless → remove them”**  

## Ridge vs Lasso:  
| Aspect            | Ridge (L2)      | Lasso (L1)          |
| ----------------- | --------------- | ------------------- |
| Penalty           | squared weights | absolute weights    |
| Behavior          | shrinks weights | sets some to zero ✅ |
| Feature selection | ❌               | ✅                   |
| Stability         | smooth          | sparse              |

Why this difference happens?  
L2: `w² → smooth penalty` :  discourages large values  
L1: `|w| → sharp corners` :  forces weights → exact zero  

**Geometric intuition**
Ridge:  
constraint → circle  
solution → shrinks all weights  

Lasso:  
constraint → diamond shape  
corners → force zero weights  

**Key hyperparameter: α (lambda)**
| Value | Effect                |
| ----- | --------------------- |
| small | weak regularization   |
| large | strong regularization |

8. When to use which?:  
Use Ridge when:  
many features contribute a little  
you don’t want to drop features  

Use Lasso when:  
feature selection is needed  
many features are irrelevant  

**Deep Insight: Regularization is a way to control model complexity without changing the model type**  


**Ridge and Lasso regression are regularized versions of linear regression that add penalty terms to the loss function to control model complexity and prevent overfitting. Ridge (L2) penalizes the squared magnitude of weights, shrinking them but retaining all features, while Lasso (L1) penalizes the absolute magnitude, driving some weights to zero and enabling feature selection. These techniques are especially useful in high-dimensional or polynomial feature settings where models are prone to overfitting, **

**Ridge(L2) has a closed form solution but Lasso(L1) needs a gradient descent solution, Ridge regression has a closed-form analytical solution because its L2 penalty is smooth and differentiable, allowing direct optimization. In contrast, Lasso regression includes an L1 penalty, which is not differentiable at zero(function is not continuous or has a sharp curve or the slope of tangent is 0(all mean no rate of change that can be calculated)), making a closed-form solution infeasible and requiring iterative optimization methods such as coordinate descent.**

**When to know to use Regularization:**  
Typical Overfitting Pattern:  
| Phase              | Train Loss | Validation Loss |
| ------------------ | ---------- | --------------- |
| Early              | ↓          | ↓               |
| Good learning      | ↓          | ↓               |
| Overfitting begins | ↓          | ⬆️ 🚨           |

**EXACT MOMENT you need Regularization:When validation performance stops improving while training performance keeps improving**  

Decision Rule:  
| Situation         | Action                     |
| ----------------- | -------------------------- |
| Train ↓, Val ↓    | ✅ No regularization needed |
| Train ↓, Val flat | ⚠️ Watch                   |
| Train ↓, Val ↑    | 🚨 ADD REGULARIZATION      |

**NOTE: Feature selection:**  
three different mechanisms that all “reduce features” but in fundamentally different ways.  

| Method                  | Purpose                  | What it actually does                         |
| ----------------------- | ------------------------ | --------------------------------------------- |
| **Correlation removal** | Data cleaning            | Removes redundant original features           |
| **PCA**                 | Dimensionality reduction | Creates **new features** (not drops directly) |
| **L1 (Lasso)**          | Regularization           | Selects features via training                 |

| Method      | Uses target (y)? | How decision is made     |
| ----------- | ---------------- | ------------------------ |
| Correlation | ❌ No             | feature-feature relation |
| PCA         | ❌ No             | variance only            |
| Lasso       | ✅ Yes            | impact on prediction ✅   |

PCA: PCA = unsupervised selection
“Which directions explain data best?”
  
Lasso: Lasso = supervised selection
“Which features help predict output best?”  

| Aspect           | PCA           | Lasso              |
| ---------------- | ------------- | ------------------ |
| Interpretability | ❌ lost        | ✅ preserved        |
| Features         | transformed   | original           |
| Goal             | compress data | improve prediction |
| Stage            | preprocessing | training           |

**Correlation-based feature removal and PCA are preprocessing techniques that operate without considering the target variable and aim to reduce redundancy or dimensionality. In contrast, L1 regularization performs feature selection during model training by penalizing weights, using the target variable to determine which features contribute to prediction and setting irrelevant ones to zero.**

## Logistic regression:  
1. Why Linear Regression Fails for Classification:  
What linear regression does: `ŷ = wᵀx + b`
output ranges `(-∞, +∞)`  

Problem 1 — Output is not bounded  
Problem 2 — Threshold instability : Small change in data → large change in prediction  
Problem 3 — MSE is wrong objective  
treats classification as regression  
penalizes distance, not classification correctness  

**intuition:Linear regression tries to "fit a line" through labels (0/1),instead of separating classes**  

**Linear regression fails because it produces unbounded outputs, uses an inappropriate loss function, and does not model class probabilities effectively.**

2. Why Logistic Regression is Needed:  

Goal for classification is `Output ∈ (0,1) -
Interpretation = probability`

Desired properties: 

bounded output ✅  
probabilistic interpretation ✅  
smooth decision boundary ✅  
robust loss function ✅  

3. What Logistic Regression Is:
Applying sigmoid function on linear score, treating linear regression ouput as an intermediate score, applying a sigmoid to convert the score into a bounder probability.  

Mathematical form:  
Step 1 — Linear part: `z = wᵀx + b`  
Step 2 — Sigmoid: `p = 1 / (1 + e^(-z))`  
Final prediction: `p(y=1 | x) = σ(wᵀx + b)` 

## Logistic Regression Mathematical Derivation

### Step 1: Define probability
Let:
p = P(y = 1 | x)

---

### Step 2: Define odds
odds = p / (1 - p)

---

### Step 3: Take logarithm (log-odds / logit)
log(p / (1 - p)) = z

---

### Step 4: Assume linear relationship
z = θ₀ + θ₁x₁ + θ₂x₂ + ... + θₙxₙ

So:
log(p / (1 - p)) = θ₀ + θ₁x₁ + θ₂x₂ + ... + θₙxₙ

---

### Step 5: Convert log form to exponential form
p / (1 - p) = e^(θ₀ + θ₁x₁ + ... + θₙxₙ)

Let:
z = θ₀ + θ₁x₁ + ... + θₙxₙ

So:
p / (1 - p) = e^z

---

### Step 6: Solve for p
p = $\frac{e^z}{1 + e^z}$

---

### Step 7: Equivalent form (sigmoid function)
$p = \frac{1}{1 + e^{-z}}$

---

### Final Model
P(y = 1 | x) = 1 / (1 + e^{-(θ₀ + θ₁x₁ + ... + θₙxₙ)})
 

4. What Logistic Regression Does:  
Interpretation:  
Takes linear score → converts to probability   
Models: `P(y = 1 | x)`

Decision rule: `if p ≥ 0.5 → class 1
else → class 0`  

Sigmoid behavior:  
| Input z        | Output |
| -------------- | ------ |
| large negative | \~0    |
| 0              | 0.5    |
| large positive | \~1    |

Sigmoid mathematical form:  

Step 1 — Odds `Odds = p / (1 - p)`  
Step 2 — Log-Odds (Logit) `log(p / (1 - p)) = wᵀx + b`  
Step 3 — Solve for p gives `p = 1 / (1 + e^(-(wᵀx + b)))` this is sigmoid.  

**Insight: Key Assumption: Logistic regression does NOT apply sigmoid randomly
It models the log-odds as a linear function**  

Decision Boundary: Boundary is still linear, Logistic regression is still a linear classifier  

7. Why Logistic Works (vs Linear Regression):  

| Aspect         | Linear Regression | Logistic Regression |
| -------------- | ----------------- | ------------------- |
| Output range   | (-∞, ∞) ❌         | (0,1) ✅             |
| Interpretation | value             | probability ✅       |
| Loss           | MSE ❌             | log-loss ✅          |
| Stability      | poor              | good ✅              |


**Logistic regression addresses the limitations of linear regression for classification by transforming the linear output through a sigmoid function, ensuring outputs lie between 0 and 1. It models the log-odds of the probability as a linear function of the input features, leading to a probabilistic interpretation and a stable classification framework using a linear decision boundary.**  


## Differential Calculus:  
* Differential calculus is used to measure how a function changes with respect to its inputs.  
* In ML, differential calculus is used to compute how the loss changes with respect to model parameters, enabling us to update weights in the direction that reduces error.  
* Let: `dL/dw = gradient`  
  Case 1: `dL/dw > 0` Function is increasing wrt w, To reduce loss: `we decrease w`  
   Case 2: `dL/dw < 0` Function is decreasing wrt w,To reduce loss: `we increase w`  

**Gradient tells you which direction increases the loss
So we move in the opposite direction**  

Gradient Descent rule: `w = w - η * (dL/dw)`  

Intuition:  
| Gradient | Meaning                       | What to do |
| -------- | ----------------------------- | ---------- |
| positive | loss increases if w increases | decrease w |
| negative | loss decreases if w increases | increase w |

* For multivariate functions, partial derivatives compute the rate of change of the loss with respect to one parameter while keeping all other parameters constant.  

Mathematical form:  
Loss = f(a)  
Update: `a → a + h`  
where: `h = -λ f’(a)`  
**If you move in negative gradient direction → loss decreases**  

**Differential calculus is used to compute the rate of change of the loss function with respect to model parameters. In machine learning, this allows us to determine how to adjust weights to minimize the loss. The gradient indicates the direction of steepest increase of the loss, so we move in the opposite direction to reduce it. For multivariate functions, partial derivatives are used to compute the rate of change with respect to each parameter while holding others constant, forming the gradient vector.**  

## Loss Function:  

Input (x, y)  
↓  
Model (parameters = weights)  
↓  
Prediction (ŷ)  
↓  
Loss Function  

1. Input (Training Data) : `(xᵢ, yᵢ),  i = 1 to m`  
xᵢ → features  
yᵢ → true label  

2. Model (parameterized function):  
Linear:  `ŷᵢ = wᵀxᵢ + b`  
Logistic: `ŷᵢ = σ(wᵀxᵢ + b)`  

3. Define Loss Function:  Loss measures error between prediction and actual:  
`L(w, b) = Σ loss(yᵢ, ŷᵢ)`  
Linear: MSE: `L = Σ (yᵢ - ŷᵢ)²`  
Logistic: Cross entropy: `L = -Σ [ yᵢ log(ŷᵢ) + (1 - yᵢ) log(1 - ŷᵢ) ]`  

4. Objective of optimization:  
minimize L(w, b): **Instead of guessing weights, we formulate a mathematical objective**  

Full Optimization Problem:  
Find (w, b) such that:  
minimize L(w, b) = Σ loss(yᵢ, model(xᵢ; w, b))  

**Why this step is critical: Convert learning into a mathematical optimization problem**  

| Concept           | Role here               |
| ----------------- | ----------------------- |
| Dot product       | builds prediction       |
| Logistic function | converts to probability |
| Loss function     | measures error          |
| Optimization      | finds best parameters ✅ |


## Closed-Form Solution:  
A direct formula that gives optimal parameters without iteration.  
For Linear Regression: `min_w ||y - Xw||²`
Matrix representation: `w = (XᵀX)⁻¹ Xᵀy`

| Term    | Meaning                |
| ------- | ---------------------- |
| X       | feature matrix         |
| y       | target vector          |
| w       | weights                |
| XᵀX     | covariance-like matrix |
| (XᵀX)⁻¹ | inverse                |

2. Where this comes from (math insight):  
To Optimize: `L(w) = ||y - Xw||²`  
Take derivative: `∂L/∂w = -2Xᵀ(y - Xw)`  
Set derivative to zero(make slope zero): `XᵀXw = Xᵀy`  
Solve: `w = (XᵀX)⁻¹ Xᵀy`

Problems:
1. computational cost : matrix inversion  
2. Not scaalable to large datasets or higher dimensions
3. Not available for many models  

Necessary vs sufficient conditions:

| Condition Type        | Maximum                  | Minimum                  |
|-----------------------|--------------------------|--------------------------|
| Necessary condition   | $\frac{dy}{dx} = 0$      | $\frac{dy}{dx} = 0$      |
| Sufficient condition  | $\frac{dy}{dx} = 0,\ \frac{d^2y}{dx^2} < 0$ | $\frac{dy}{dx} = 0,\ \frac{d^2y}{dx^2} > 0$ |

Necessary condition: “This must be true, but it alone is not enough”  
Sufficient condition: “If this is true, then we are guaranteed the result”

Apply to optimization:
Necessary condition: `∇L(w) = 0`,  
slope is flat  
candidate for min/max/saddle  

Sufficient condition: `∇L(w) = 0 
AND
∇²L(w) > 0`    
flat slope ✅  
curve opens upward ✅  
→ guaranteed minimum ✅  
**NOTE: A positive second derivative indicates that the loss function is locally convex (curving upward), ensuring that a point where the first derivative is zero is a minimum. This guarantees that any small deviation from that point increases the loss.**     

If sufficient condition is TRUE:  
👉 necessary condition is automatically TRUE ✅  

## Gradient Descent:  
let:  
`Loss: f(a)`   
`Weight: a`    
`Update: h = -λ f’(a),  λ > 0 `, "Move in negative gradient direction"  
f'(a) denotes derivate of loss function at a,(the rate of change in the direction of increasing input)  

f’(a) → gradient (direction of increase)  
-f’(a) → opposite direction (decrease)  
λ > 0 → step size / learning rate  
Gradient = “which way increases loss”  
Negative gradient = “which way decreases loss”  
**Yes, the negative sign is what makes h point in the opposite direction of the gradient. Since the gradient points toward increasing loss, defining h = -λ f’(a) ensures we move in the direction that reduces the loss.**  

Intuition:  
Imagine you are standing on a hill:  
Gradient → arrow pointing uphill  
Negative gradient → arrow pointing downhill  

Key expression: `f(a + h) - f(a)`  

Result: `f(a + h) - f(a) < 0 ⇒ f(a + h) ≤ f(a)`

Derivation:  
From earlier: `f(a + h) ≈ f(a) + h f’(a)`  
Substitute for h: `f(a) - λ (f’(a))²`  
Since: `λ > 0; (f’(a))² ≥ 0`  implies `f(a + h) ≤ f(a)`  
Final formula: `a ← a - λ f’(a)`,"update each ANN weight 'a' as **-λ f’(a)**, where λ is the learning rate"  

**The update step h=−λf′(a)h = -\lambda f'(a)h=−λf′(a) is defined such that it always moves in the direction that decreases the loss. Depending on the sign of the gradient f′(a)f'(a)f′(a), the update hhh can be either positive or negative, ensuring movement toward the minimum.**
  
Case 1:  `f’(a) > 0` , increasing a increases loss  
so, `h = -λ f’(a) < 0`, "Move left (decrease a)"  

Case 2: `f’(a) < 0`, increasing aaa decreases loss  
so, `h = -λ f’(a) > 0`, "Move right (increase a)"  

**The gradient is mathematically defined to point in the direction of the steepest increase of a function. It does not randomly point toward increase or decrease — it always indicates the direction of maximum increase. To minimize the function, we move in the negative gradient direction, which corresponds to the steepest decrease.**  

### Gradient Descent Visualization: 
Formula : `aₜ₊₁ = aₜ - λ f’(aₜ)`  
1. Start at random point: `a₀`  
2. Compute gradient: `f’(a₀)`  
3. Update weight: `a₁ = a₀ - λ f’(a₀)`  

Repeat: `a₂ = a₁ - λ f’(a₁)`. **"Each step moves closer to minimum"**  

NOTE:  
Large steps → fast but unstable  
Small steps → slow but stable  

### Gradient convergence evaluation:   

Algorithm for gradient descent:  
Step 1: initialize weights 'a' randomly.  
Step 2: repeat gradient descent until convergence  
MultiVariable formula:  
$$
\theta_j^{t+1} = \theta_j^t - \eta \left( \frac{\partial L}{\partial \theta_j} \right), \ \text{for all } j
$$  
θ = model parameters (weights + bias)  
j = index of parameter (θ₁, θ₂, θ₃, …)  
t = current iteration  
θⱼ^t     → current value of parameter  
θⱼ^(t+1) → updated value of parameter  
r -> same as λ or η(learning rate or step size)  
`∂L / ∂θⱼ`= Gradient term, partial derivative of loss w.r.t parameter θⱼ, "tells how sensitive loss is to this parameter"  \

Key question: “How to check convergence?”  
Answer:  
Method 1: Fixed iterations,"Run for k steps"  
Method 2: Parameter change is small  

### Loss vs Gradient vs Update rule:
# Gradient Descent — Core Components

### 1. Loss Function (What it measures)

Loss measures **how wrong the model is overall**.

- It quantifies the difference between predicted and actual values.

Examples:

Linear Regression:
L = (ŷ − y)²

Logistic Regression:
L = − [ y log(ŷ) + (1 − y) log(1 − ŷ) ]

✅ Intuition:
“How bad are my predictions?”

---

### 2. Gradient (What it measures)

Gradient measures **how the loss changes with respect to model parameters**.

Mathematically:
∇L = ∂L/∂θ

✅ It provides:
- Direction → where loss increases fastest
- Magnitude → how sensitive loss is to parameter changes

✅ Key insight:
Gradient is NOT the error itself  
It is the **rate of change of loss**

---

### 3. Update Rule (What it does)

Update rule adjusts parameters to **reduce the loss**.

General form:
θ ← θ − r ∇L(θ)

Where:
- r = learning rate

✅ Intuition:
- Gradient → tells direction of increase
- Update → moves in opposite direction (decrease)

---

### ✅ Combined Flow

Error → Loss → Gradient → Update

---

### ✅ Clean Interpretation

- Loss → measures how wrong the model is
- Gradient → tells how loss changes with parameters
- Update → adjusts parameters to reduce loss

---

### ✅ Important Identity

Error (from loss):
(ŷ − y)

Correction (used in update):
(y − ŷ) = − (ŷ − y)

✅ Same signal, different roles:
- (ŷ − y) → measures error
- (y − ŷ) → indicates correction direction


###  Gradient Descent for Linear Regression:

1. Model + Loss:  
Model:  
`ŷᵢ = F(xᵢ) = wᵀxᵢ + b`   
Loss (MSE):  
`E = Σ (F(xᵢ) − yᵢ)²`
2. Slide Form (Per-parameter update)  

$\frac{\partial E}{\partial \theta_0} = 2 \sum \left(F(x^{(i)}) - y^{(i)}\right)$  

$\frac{\partial E}{\partial \theta_1} = 2 \sum \left(F(x^{(i)}) - y^{(i)}\right) \cdot x_1^{(i)}$

3. Update rule  
$\theta_j \leftarrow \theta_j - r \cdot 2 \sum \left(F(x^{(i)}) - y^{(i)}\right) \cdot x_j^{(i)}$  
Why feature xⱼ appears?  
Because:  
F(x) = θ₀ + θ₁x₁ + ...  
d/dθⱼ (θⱼ xⱼ) = xⱼ  
⇒ feature becomes multiplier in gradient  

**Insight: Gradient = (prediction − actual) × feature**  

### Intuition (VERY IMPORTANT):  

Update ∝ (error) × (feature value)

If:
- error large → bigger update
- feature large → stronger influence

⇒ model corrects itself based on feature contribution to error  

`Weights update = learning_rate × (error × feature contribution)`

### Vector Form: 

Prediction : `ŷ = Xw`  
Loss: `E = ||y − Xw||²`  
Gradient: `∇E = 2 Xᵀ (Xw − y)`

Update rule:
Form 1(standard gradient form): `w ← w − r * 2 Xᵀ (Xw − y)`  
Form 2(rewritten using residuals): `w ← w + r * 2 Xᵀ (y − Xw)`  
**NOTE: notice how signage changes here Xw − y denoted predicted - actual, where as y − Xw represents actual - predicted, even though they are same mathematically, the intuition is different**

| Form  | Perspective               | Use case       |
| ----- | ------------------------- | -------------- |
| ŷ − y | error (what went wrong)   | derivation     |
| y − ŷ | correction (how to fix) ✅ | implementation |

**y^​−y represents the prediction error from the model’s perspective, while y−y^y − \hat{y}y−y^​ represents the corrective adjustment needed to improve the prediction. Both are mathematically equivalent but differ in interpretation, Both y^−y\hat{y} - yy^​−y and y−y^y - \hat{y}y−y^​ lead to identical gradient descent updates, as the difference in sign is compensated by the update rule. The only thing that matters is moving in the direction that reduces the loss, not how the expression is written.**  
 
`update = learning_rate × direction_of_improvement`,  
Where that direction can be written in two ways:  
as a negative gradient  
or as a positive correction signal  

### Gradient descent for logistic regression:  
Step 1:  
Model definition: `ŷ = σ(z) = 1 / (1 + e^(-z))`  
where z= `z = wᵀx + b`  
Step 2:  
Loss function: Unlike linear regression (MSE), here we use: log-loss/cross-entropy  
`L = - Σ [ yᵢ log(ŷᵢ) + (1 - yᵢ) log(1 - ŷᵢ) ]`  

Step 3 — Gradient result:  
After derivation : `∂L / ∂w = Σ (ŷᵢ - yᵢ) xᵢ`  
**Key Observation: Looks VERY similar to linear regression**  
**Core insight  
✅ Same gradient form  
✅ Different meaning of ŷ1**  

Intuition: `gradient ∝ (prediction − actual) × feature`  
BUT now:  
prediction = probability, not raw score  

Update Rule : `w ← w − r Σ (ŷᵢ − yᵢ) xᵢ`  
Vector form: `w ← w − r Xᵀ (ŷ − y)` OR equivalently: `w ← w + r Xᵀ (y − ŷ)`  

Compare with linear regression:  
| Component  | Linear         | Logistic         |
| ---------- | -------------- | ---------------- |
| Prediction | wᵀx            | sigmoid(wᵀx)     |
| Loss       | MSE            | Log-loss         |
| Gradient   | (ŷ − y)x       | (ŷ − y)x ✅       |
| Update     | same structure | same structure ✅ |

**CRITICAL INSIGHT: Logistic regression gradient collapses beautifully into the same error × feature form**  

Interpretation:  
If prediction too high → decrease weights  
If prediction too low → increase weights  

**"In logistic regression, despite the non-linear sigmoid transformation and the use of a log-loss function, the gradient simplifies to the difference between predicted probability and actual label multiplied by feature values. This results in a gradient descent update rule structurally identical to linear regression, enabling efficient optimization using the same framework."**  

### Through a probabilistic view:  
`Likelihood → Log-Likelihood → Maximize → Gradient`  

Likelihood Function:  
`P(y=1 | x) = ŷ = σ(wᵀx)`, probability of class 1  
`P(y=0 | x) = 1 − ŷ`, probability of class 0  

For one data point: `P(y | x) = ŷ^y (1 − ŷ)^(1−y)`

Multi variable Formula:  
`LR(x) = σ(wᵀx)`, shorthand for probability of class  
`1-LR9x)`, probability of class not happening  
as we know `LR(X) + (1-LR(x)) = 1`  
we can write this as a general expression, `P(y | x; θ) = (LR(x))^y × (1 − LR(x))^(1−y)`  

Case 1:  
if we take y=1  
P(y=1|x) = (LR(x))¹ × (1 − LR(x))⁰  
P(y=1|x) = LR(x) × 1  
P(y=1|x) = LR(x)  
Case 2:  
P(y=0|x) = (LR(x))⁰ × (1 − LR(x))¹  
P(y=0|x) = 1 × (1 − LR(x))  
P(y=0|x) = 1 − LR(x)  

**This single general expression formula automatically selects the correct probability depending on y**  

Now we can write: `Likelihood = Π P(yᵢ | xᵢ; θ)`  
Substitute: our general expression, we get `L(θ) = Π [LR(xᵢ)^yᵢ × (1 − LR(xᵢ))^(1−yᵢ)]`  

**This becomes the likelihood function we optimize**  

Now, we convert this to logg-likelihood as this becomes too complex to manage  
Final likelihood function becomes:  
$\log L(\theta) = \sum_{i=1}^{n} \left[ y^{(i)} \log LR(x^{(i)}) + (1 - y^{(i)}) \log (1 - LR(x^{(i)})) \right]$  

**"The slide defines the probabilistic model of logistic regression, where the model output LR(x) represents the probability of class 1. The probability of class 0 is its complement. These are combined into a single compact expression P(y∣x;θ)=(LR(x))^y(1−LR(x))^1−yP(y|x; θ) = (LR(x))^y (1 - LR(x))^{1-y}P(y∣x;θ)=(LR(x))y(1−LR(x))1−y, which correctly selects the appropriate probability based on the value of y. This formulation is fundamental for defining the likelihood function used in maximum likelihood estimation."**  


### Key Insight: 
**Sigmoid gives probability for one prediction
Likelihood combines probabilities across all data points to evaluate the model**

**NOTE: In linear regression, we define a loss function (like MSE) and use partial derivatives to understand how each parameter affects the loss and optimize it using gradient descent. In logistic regression, we model probabilities and define a likelihood over the dataset, which is then converted into a loss function (negative log-likelihood), and we use gradient descent in the same way to optimize the parameters.** 

1. Apply stochastic gradient ascent  
important: ASCENT vs DESCENT  
`Gradient DESCENT → minimize loss` vs `Gradient ASCENT → maximize likelihood`  
Why ascent? We want to maximize: log L(θ)(probability of class 1), not minimize error  

Final Update rule:  $\theta_j^{new} = \theta_j^{old} + r \cdot \frac{\partial \log(L(\theta))}{\partial \theta_j}$  
✅ + sign instead of −, because ascent  
Meaning:  
Move in direction of increasing likelihood  
Gradient tells how likelihood increases  

Interpretation:  
If y = 1 → maximize log(ŷ)  
If y = 0 → maximize log(1 − ŷ)  
👉 Model is pushed toward correct predictions  

### Final Gradient Formula:  
$\frac{\partial \log(L(\theta))}{\partial \theta_j} = \left( y^{(i)} - LR(x^{(i)}) \right) \cdot x_j^{(i)}$  
`Gradient = (actual − predicted) × feature`  

| Form     | Meaning       |
| -------- | ------------- |
| (ŷ − y)x | descent form  |
| (y − ŷ)x | ascent form ✅ |

**"This slide formulates logistic regression training using maximum likelihood estimation. Instead of minimizing loss, it maximizes the log-likelihood of the observed data using stochastic gradient ascent. The gradient simplifies to (y − ŷ)x, which intuitively represents a correction signal weighted by feature values, enabling efficient parameter updates using one sample at a time."**  

**Note: Logistic regression is usually implemented using gradient descent, just like linear regression — the difference is only in how the loss is defined.**

**Linear regression minimizes mean squared error using gradient descent, while logistic regression maximizes likelihood (or equivalently minimizes cross-entropy loss). Both ultimately lead to similar gradient-based update rules of the form error × feature, where the choice between (ŷ−y) or (y−ŷ) only affects the sign convention and not the actual direction of optimization.** 


**“Logistic regression maximizes likelihood by doing gradient descent on the negative log-likelihood”** 

**Logistic regression maximizes likelihood by minimizing the negative log-likelihood using gradient descent. The sign differences in the update equations arise from how the loss function is defined, while the gradient descent algorithm itself remains unchanged.**

**Important note on signage and y−ŷ or ŷ−y :**  
1. Always think in terms of gradient descent: `θ ← θ − r ∇L(θ)`, This never changes  
2. Loss function defines everything  
Linear regression: `L = (ŷ − y)²`  
Logistic regression: `L = − [ y log(ŷ) + (1−y) log(1−ŷ) ]`  
The loss function already encodes direction  

3. Gradient naturally comes out as: `∇L ∝ (ŷ − y) × x`  


### Batch Gradient Descent:
Uses entire dataset to compute gradient before updating weights.  
Formula: `w ← w − r * (1/m) Σ (∂L/∂w over all samples)`  
🧠 Intuition:  
Look at all data  
compute average gradient  
update once 
 
Visual intuition:  
* Smooth path  
* Stable convergence  

✅ Pros:   
✅ Stable updates  
✅ Converges smoothly  

❌ Cons:  
❌ Slow for large datasets  
❌ Expensive computation, not GPU friendly
❌ may overfit

### Stochastic Gradient Descent (SGD):
Updates weights using one sample at a time.  
Formula: `w ← w + r (yᵢ − ŷᵢ) xᵢ` 

🧠 Intuition:  
Look at only one data point  
update immediately  

Visual intuition:  
* Path is noisy
* Jumping around minimum

✅ Pros:  
✅ Very fast updates  
✅ Works well for large data  
✅ Helps escape local minima  

❌ Cons:  
❌ Noisy updates - loss curve may not be ideal  
❌ Doesn’t converge smoothly  
❌ Under use of GPU  

###  Mini-batch Gradient Descent (MOST IMPORTANT):  
Uses small batches of data (e.g., 32, 64, 128 samples)  
Formula: `w ← w − r * (1/b) Σ (gradient over batch)`  

🧠 Intuition:  
Balance between:  
Batch ✅ (stable)  
SGD ✅ (fast)  

Visual intuition:  
* Some noise  
* Still converges  

✅ Pros:  
✅ Faster than batch  
✅ More stable than SGD  
✅ Industry standard ✅  

❌ Cons:  
❌ Requires tuning batch size  

### Epochs and Iterations:
Epoch: "One complete pass over the entire dataset"  

Iteration: "One parameter update step"  

Relationship: "Iterations per epoch = total samples / batch size"  

Comparison:  
| Method       | Data Used   | Speed     | Stability   | Use Case          |
| ------------ | ----------- | --------- | ----------- | ----------------- |
| Batch GD     | All data    | Slow      | Very stable | Small datasets    |
| SGD          | 1 sample    | Very fast | Noisy       | Very large data   |
| Mini-batch ✅ | Small batch | Fast      | Stable      | Industry standard |

**Batch, stochastic, and mini-batch gradient descent differ only in how much data is used to estimate the gradient at each update step. While batch gradient descent computes exact gradients using the full dataset, stochastic gradient descent uses a single sample leading to noisy updates, and mini-batch strikes a balance by using small subsets of data, making it the preferred method in practice due to its efficiency and stability.**