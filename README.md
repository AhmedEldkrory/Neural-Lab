# Neural Lab

Neural Lab is a single, browser-based workbench for building, training, inspecting, and learning about feed-forward artificial neural networks. Its interactive 3D scene and every prediction, loss, gradient, and weight update are driven by the same TypeScript neural-network engine.

## What you can do

- Build and edit layered networks, neurons, connections, weights, and biases.
- Run a forward pass and inspect each neuron's weighted sum, bias, activation, and output.
- Train with real backpropagation using batch or online updates, MSE or binary cross-entropy, optional momentum, and L2 weight decay.
- Explore XOR, AND, OR, NAND, NOT, 3-bit parity, and a small linear-regression task.
- Watch activations and signals in a 3D React Three Fiber workspace.
- Follow training metrics and decision surfaces, inspect the XOR challenge, and read explanations tied to the active network.
- Save and restore a network in the browser or import/export its JSON representation.

## Technology

- TypeScript and React 18
- Vite for development and production builds
- Three.js, React Three Fiber, and Drei for the 3D workspace
- Zustand for application state
- Recharts for training analytics
- Vitest for the engine, state, theme, and XOR tests

The project runs entirely in the browser. It has no backend and sends no model inputs to an external service. Networks can be saved in browser `localStorage` or exported as JSON.

## Requirements

- Node.js 18 or newer
- npm
- A modern browser; WebGL is needed for the 3D scene. The rest of the application remains usable when WebGL is unavailable.

## Run locally

```bash
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). Start on the Dashboard and use the Quick start card, or open the XOR Challenge from the sidebar.

## Verify

```bash
npm test
npm run build
npm run verify:xor
```

`npm test` runs the unit and behavior suite. `npm run build` type-checks the project and creates a production bundle in `dist/`. `npm run verify:xor` trains the default 2-2-1 network from scratch, prints all four predictions, and repeats the check with three additional seeds.

## Verified XOR run

The default recipe uses a fully connected 2-2-1 sigmoid network, MSE, batch gradient descent, learning rate 2.0, momentum 0.9, seed `20261102`, and a budget of 1,200 epochs. The reproducible run passed after 364 epochs, with loss 0.008925 and all four XOR cases classified correctly at threshold 0.5:

| Inputs | Expected | Output | Class |
|---|---:|---:|---:|
| 0, 0 | 0 | 0.0837 | 0 |
| 0, 1 | 1 | 0.8942 | 1 |
| 1, 0 | 1 | 0.9126 | 1 |
| 1, 1 | 0 | 0.0992 | 0 |

These are training-set results for the four examples used by the XOR challenge; the project does not claim held-out generalisation performance.

## Documentation

- [Technical report (PDF)](docs/output/Artificial_Neural_Network_Lab_Technical_Report.pdf)
- [Application screenshots](docs/screenshots/)

## Project structure

```text
src/
  engine/       Pure TypeScript model, activations, forward/backprop, trainer, datasets, and builder
  store/        Zustand state, training orchestration, persistence, and UI actions
  components/   React interface, panels, charts, visuals, and 3D scene
  pages/        Dashboard, Network Builder, Simulator, Training Lab, XOR Challenge, Learning Center
  content/      Explanations and learning material
  lib/          Shared colors and WebGL capability check
tests/          Engine, state, theme, and XOR tests
scripts/        Deterministic XOR verification command
docs/
  output/       Final technical report PDF
  screenshots/ Verified screenshots of the running website
```

## Neural-network model

For each non-input neuron, the engine computes `z = Σ(wᵢxᵢ) + b` and `a = f(z)`. It accumulates gradients by walking the network in reverse topological order, then applies gradient descent with optional momentum and weight decay. The engine is independent of React and Three.js and is tested separately from the interface.
