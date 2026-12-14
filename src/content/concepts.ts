/**
 * Educational copy for the Learning Center. Kept as data so the page stays a
 * renderer and the text can be reused by tooltips elsewhere.
 */

export interface Concept {
  id: string;
  title: string;
  question: string;
  formula?: string;
  body: string[];
  /** Short line tying the concept to what the user can do in Neural Lab. */
  tryIt: string;
  /** Semantic hue: accent = mechanism, gold = training, sage = capability, danger = limit. */
  accent: 'accent' | 'gold' | 'sage' | 'danger';
}

export const CONCEPTS: Concept[] = [
  {
    id: 'neuron',
    title: 'What is a neuron?',
    question: 'The smallest unit that actually computes something.',
    formula: 'a = f( Σ wᵢxᵢ + b )',
    body: [
      'An artificial neuron receives several numbers x₁, x₂, …, it multiplies each one by a private weight wᵢ, adds them all up, adds a bias b, and finally squeezes the result through an activation function f. The single number that comes out is its activation a, and that is what it forwards to the next layer.',
      'The bias is not a decoration: it shifts the activation curve left or right, so a neuron can fire even when all of its inputs are zero. Without biases the network could only ever draw lines through the origin.',
      'In Neural Lab input neurons are special: they do no math at all, they simply publish the numbers of the dataset. Every other neuron in the workspace performs exactly the formula above, and you can see its real numbers in the inspector.',
    ],
    tryIt: 'Click any sphere, then open "Step-by-step calculation" — the panel re-runs the arithmetic of that very neuron.',
    accent: 'accent',
  },
  {
    id: 'weights-biases',
    title: 'What are weights and biases?',
    question: 'The only things a network is allowed to learn.',
    formula: 'z = w₁x₁ + w₂x₂ + … + b',
    body: [
      'A weight measures how much a connection matters and in which direction. Positive weights are excitatory (they push the target neuron up), negative weights are inhibitory (they pull it down). A weight of zero literally disconnects the pair: the signal contributes nothing.',
      'A bias belongs to the neuron rather than to a connection. It sets the firing threshold: how strong the incoming evidence has to be before the neuron becomes active.',
      'During training the network changes nothing else. Every gradient the engine computes is either ∂Loss/∂w or ∂Loss/∂b, and every update is w ← w + Δw, b ← b + Δb. That is why the 3D view recolours the wires as they grow and shrink.',
    ],
    tryIt: 'Type a new weight in the connection inspector, or drag the bias field and press Run in the forward-propagation panel to see the output move.',
    accent: 'gold',
  },
  {
    id: 'activation',
    title: 'What is an activation function?',
    question: 'Without it, a deep network would be one big straight line.',
    formula: 'a = f(z)',
    body: [
      'The activation function decides how a neuron turns its raw weighted sum z into an output. If f were the identity, stacking two layers would still be a single linear map — matrix multiplication composes into matrix multiplication. Non-linearity is what lets a network bend space and learn a shape a straight line can never describe.',
      'Each function has a trade-off. Sigmoid squashes into (0,1) and reads like a probability, but saturates: for |z| > 5 its derivative is almost zero, so learning slows to a crawl. Tanh is zero-centred and usually trains faster in hidden layers. ReLU is cheap and never saturates on the positive side, but a neuron stuck in the negative zone outputs 0 and receives no gradient (a "dead" neuron); Leaky ReLU patches that with a small negative slope. Linear is reserved for regression outputs where you want the raw number back. Step is the hard binary choice — the neuron fires or it does not — so every answer is exactly 0 or 1, never a maybe in between.',
      'The derivative matters as much as the function itself, because backpropagation multiplies gradients by f′(z). Every activation here ships an analytically correct derivative expressed through the already computed output, which is the numerically cheapest form. Step is the one exception: a hard switch has no slope where it matters, so the engine keeps the classic perceptron convention f′(z) = 1. That turns each update into Rosenblatt\'s rule Δw = η·(target − output)·x — a full-size correction instead of a fraction of one, which is exactly why the learning rate has to come down when you switch to it.',
    ],
    tryIt: 'Switch a hidden neuron to ReLU and watch the particles stop when its activation is 0 — no signal, no gradient.',
    accent: 'gold',
  },
  {
    id: 'forward',
    title: 'What is forward propagation?',
    question: 'Passing the inputs through the network to get an answer.',
    formula: 'x⁽ˡ⁾ → z⁽ˡ⁾ = W⁽ˡ⁾x⁽ˡ⁻¹⁾ + b⁽ˡ⁾ → a⁽ˡ⁾ = f(z⁽ˡ⁾)',
    body: [
      'Forward propagation is the evaluation order you see animated in the workspace: the input layer publishes its values, the first hidden layer computes its weighted sums and activations, then the next layer, all the way to the output. The engine sorts the neurons topologically first, so even a hand-made, sparsely wired graph is evaluated in a valid order.',
      'Each connection carries one number: the activation of its source neuron. Each neuron collects the terms wᵢxᵢ and sums them. That sum plus the bias is z, and f(z) is what the neuron passes on.',
      'The result is compared with the expected output through a loss function — that single number is what training tries to make as small as possible.',
    ],
    tryIt: 'Press Run in the forward-propagation panel and follow the particles layer by layer; the numbers under the neurons are the real activations.',
    accent: 'accent',
  },
  {
    id: 'backprop',
    title: 'What is backpropagation?',
    question: 'Assigning the blame for the error, connection by connection.',
    formula: 'δⱼ = f′(zⱼ) · Σₖ δₖ wⱼₖ   ∂L/∂wᵢⱼ = δⱼ xᵢ   ∂L/∂bⱼ = δⱼ',
    body: [
      'Backpropagation is the chain rule applied to the graph, walked backwards. The output neurons get their error term directly from the loss derivative times f′(z). Every neuron further back accumulates the errors of the neurons it feeds, weighted by the connections that carried them, and multiplies once by its own f′(z).',
      'Once a neuron knows its δ, the gradient of each incoming weight is simply δ times the activation that arrived on that wire. That is why the same signal that flowed forward is what makes the backward pass so cheap: everything needed was already stored during forward propagation.',
      'A common trap this engine handles explicitly: when a neuron feeds several children, the Σₖ δₖ wⱼₖ must be fully accumulated before f′(z) is applied — multiplying by the derivative too early gives wrong gradients that still "sort of" train. The test suite checks the analytic gradients against central finite differences, so the maths is verified, not assumed.',
      'With MSE loss and a sigmoid output the derivative simplifies beautifully: the ∂f/∂z term cancels, leaving 2(a − y)/n. For binary cross entropy the same cancellation happens against the log-likelihood, which is why BCE is the natural companion of a sigmoid output.',
    ],
    tryIt: 'Select a connection and read ∂Loss/∂w in the inspector — it is the batch gradient recomputed for the current dataset.',
    accent: 'gold',
  },
  {
    id: 'gradient-descent',
    title: 'What is gradient descent?',
    question: 'How a gradient becomes an actual change in the weights.',
    formula: 'v ← μv − η(∇L + λw)   w ← w + v',
    body: [
      'The gradient points uphill — towards increasing loss. Gradient descent therefore steps in the opposite direction, scaled by the learning rate η. Too small and the run takes forever; too large and the parameters bounce across the valley and diverge.',
      'Momentum adds a memory term v: the update keeps some of its previous speed, which helps roll through flat plateaus and small symmetric saddles instead of stalling on them. μ = 0 recovers plain gradient descent.',
      'Batch mode averages the gradients of all samples before applying one update; online mode updates after every single sample, which is noisier but often escapes bad regions faster. L2 weight decay (λ) adds a gentle pull towards smaller weights.',
      'One epoch = one full pass over the dataset. The loss you see on the chart is recomputed with the weights after that update, so the curve is a truthful record of the run.',
    ],
    tryIt: 'Set the learning rate to 0.1 and train XOR: the loss barely moves. Put it back to 2 with momentum 0.9 and watch it collapse.',
    accent: 'sage',
  },
  {
    id: 'perceptron-xor',
    title: 'Why can\u2019t a single-layer perceptron solve XOR?',
    question: 'The result that nearly killed neural networks twice.',
    formula: 'y = H(w₁x₁ + w₂x₂ + b)',
    body: [
      'A single-layer perceptron draws one straight line through the (A, B) plane and calls everything on one side 1, everything on the other side 0. XOR asks for the opposite: the points (0,1) and (1,0) must be 1 while (0,0) and (1,1) must be 0. Those two positive points sit on opposite sides of every line that separates them from the negatives, so no choice of w₁, w₂, b can be correct on all four rows.',
      'The formal word is linear separability. AND, OR and NAND are linearly separable and a single layer learns them in a handful of epochs. XOR is the smallest example that is not, which is exactly why it became the standard benchmark.',
      'This is not a limitation of the optimiser — more epochs will not help, because the best the model can do is average out the four rows and sit near 0.5 on all of them (a loss stuck at 0.125). Minsky and Papert proved this in 1969 and the field stalled for a decade.',
      'Neural Lab proves it experimentally instead: load the "Single-layer perceptron (2-1)" preset and train it on XOR. It will never pass, and the evaluation table shows why — every output collapses onto the same value.',
    ],
    tryIt: 'Load the single-layer preset, train XOR, and compare the scoreboard with the 2-2-1 run.',
    accent: 'danger',
  },
  {
    id: 'hidden-layer',
    title: 'Why does XOR need a hidden layer?',
    question: 'Two bends in space are enough to solve it.',
    formula: 'h = σ(Wx + b),  y = σ(vᵀh + c)',
    body: [
      'A hidden layer changes the geometry. Each hidden neuron draws its own line, and the output neuron no longer works on (A, B) but on the new coordinates (h₁, h₂) produced by those lines. In that transformed space the four XOR corners become linearly separable again, so a single straight decision boundary is enough.',
      'Read it as: the first layer builds features, the second layer combines them. With two hidden neurons one can act roughly like "is at least one input on?" (OR) and the other like "are both inputs on?" — the output then computes OR AND NOT(second feature). That is literally XOR built from two simpler decisions.',
      'Two hidden neurons is the minimum. Four make convergence noticeably faster and more reliable, because the network starts with more directions available and is less likely to be trapped in a symmetric saddle where both hidden neurons collapse onto the same feature.',
      'Deeper or wider networks are not "better" per task: XOR cannot need more than one hidden layer. Extra capacity mainly makes optimisation easier and overfitting more possible.',
    ],
    tryIt: 'Train 2-2-1 a few times, then switch to the 2-4-1 preset and compare how quickly the loss drops.',
    accent: 'sage',
  },
  {
    id: 'loss-metrics',
    title: 'Loss, accuracy and the decision threshold',
    question: 'What the charts are actually showing.',
    formula: 'MSE = (1/n)Σ(a − y)²   BCE = −(1/n)Σ[y·ln a + (1−y)·ln(1−a)]',
    body: [
      'Mean squared error measures how far the outputs are from the targets, in squared units. It is smooth, bounded and works with any output range, which makes it a safe default for tiny logic tasks. Binary cross entropy punishes confident mistakes much harder, and it pairs naturally with a sigmoid output because its gradient cancels the sigmoid derivative.',
      'Loss is a continuous quality signal, but "did it solve XOR?" is a yes/no question. That is what the decision threshold is for: an output above 0.5 counts as 1, below counts as 0. Accuracy counts how many samples land on the correct side.',
      'A network can be perfectly correct at the threshold and still have a non-zero loss (outputs of 0.51 and 0.49 are "right" but not confident). Neural Lab therefore only declares success after several consecutive epochs where every sample is on the correct side, and keeps training afterwards until the loss is decisive. Nothing is rounded up into a pass.',
    ],
    tryIt: 'Drag the threshold to 0.95 and watch the scoreboard: borderline predictions stop counting as correct.',
    accent: 'gold',
  },
];

/** Mini glossary shown at the bottom of the Learning Center. */
export const GLOSSARY: { term: string; definition: string }[] = [
  { term: 'Epoch', definition: 'One complete pass over the training set, followed by one weight update (batch mode).' },
  { term: 'Batch / online update', definition: 'Average all gradients then step, or step after every single sample.' },
  { term: 'Local minimum', definition: 'A valley in the loss surface where every direction looks uphill, so gradient descent stops.' },
  { term: 'Saddle point', definition: 'Flat in some directions, downhill in others. The classic XOR stall: two hidden neurons learn the same feature.' },
  { term: 'Saturation', definition: 'Operating far out on a sigmoid where f′(z) ≈ 0, so gradients vanish and learning freezes.' },
  { term: 'Vanishing gradient', definition: 'Successive multiplication of small derivatives through many layers, starving early layers.' },
  { term: 'Linear separability', definition: 'Whether a single hyper-plane can divide the classes. XOR fails it, which is the whole point.' },
  { term: 'Feature learning', definition: 'The hidden layer rewriting the input coordinates into a space where the task is easy.' },
];
