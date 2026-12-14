import { Component, useEffect, useRef, useState, useMemo, useCallback, type ReactNode } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Grid, OrbitControls } from '@react-three/drei';
import { Plane, Raycaster, Vector2, Vector3, type PerspectiveCamera } from 'three';
import { useLab } from '../../store/labStore';
import { Icon } from '../ui/icons';
import type { NeuronSpec } from '../../engine';
import { NeuronNode } from './NeuronNode';
import { ConnectionEdge } from './ConnectionEdge';
import { SignalFlow } from './SignalFlow';
import { LayerPlates } from './LayerPlates';
import { pulseState } from './pulse';
import { PALETTE } from '../../lib/colors';
import { hasWebGL } from '../../lib/webgl';

/** Shown instead of the canvas when WebGL cannot be initialised at all. */
function WorkspaceFallback({ reason }: { reason: string }) {
  const neuronCount = useLab((s) => s.engine.neuronCount);
  const connectionCount = useLab((s) => s.engine.connectionCount);
  const layerCount = useLab((s) => s.engine.layerCount);

  return (
    <div className="flex h-full w-full items-center justify-center p-4">
      <div className="max-w-[420px] rounded-card border border-lab-border/70 bg-lab-panel/80 p-4 text-center shadow-panel">
        <div className="text-[13px] font-semibold text-lab-text">3D workspace unavailable</div>
        <p className="mt-2 text-[11.5px] leading-relaxed text-lab-muted">
          {reason} This machine could not start a WebGL context, so the spheres and signal particles cannot be drawn.
        </p>
        <p className="mt-2 text-[11.5px] leading-relaxed text-lab-muted">
          Everything else keeps working: the builder, the inspectors, training and the XOR verdict all run on the neural
          engine, not on the GPU. The network in memory is {layerCount} layers · {neuronCount} neurons ·{' '}
          {connectionCount} connections.
        </p>
      </div>
    </div>
  );
}

/**
 * Keeps a renderer failure inside the canvas. Without it a thrown WebGL error
 * unmounts the whole React tree and the user is left with a blank page.
 */
class SceneBoundary extends Component<{ children: ReactNode }, { reason: string | null }> {
  override state: { reason: string | null } = { reason: null };

  static getDerivedStateFromError(error: unknown): { reason: string | null } {
    return { reason: (error as Error)?.message ?? 'The 3D renderer stopped unexpectedly.' };
  }

  override render(): ReactNode {
    if (this.state.reason) return <WorkspaceFallback reason={this.state.reason} />;
    return this.props.children;
  }
}

/** Keeps the shared pulse clock in sync with the store (manual + training pulses). */
function PulseDriver() {
  const pulseToken = useLab((s) => s.pulseToken);
  const status = useLab((s) => s.training.status);

  useEffect(() => {
    pulseState.running = status === 'running';
  }, [status]);

  useEffect(() => {
    if (pulseState.token !== pulseToken) {
      pulseState.token = pulseToken;
      pulseState.t0 = performance.now() / 1000;
    }
  }, [pulseToken]);

  useFrame(() => {
    if (pulseState.running) return;
    // Re-arm the one-shot pulse whenever the store fires a new forward pass.
    const token = useLab.getState().pulseToken;
    if (pulseState.token !== token) {
      pulseState.token = token;
      pulseState.t0 = performance.now() / 1000;
    }
  });

  return null;
}

/**
 * Camera handling: an eased reset plus a short focus nudge when a neuron is selected.
 *
 * A reset frames the whole network from its current bounding box and the canvas aspect
 * ratio, so neither the input nor the output layer (nor their floating labels) is clipped.
 * Instead of snapping, the move is interpolated over half a second and is abandoned the
 * moment the user touches the canvas, so the controls never fight the animation.
 */
function CameraController({
  enabled,
  controlsRef,
  focusInset = 0,
}: {
  enabled: boolean;
  controlsRef: ControlsRef;
  /** Fraction of the canvas width that an overlay panel covers on the right. */
  focusInset?: number;
}) {
  const camera = useThree((state) => state.camera) as PerspectiveCamera;
  const size = useThree((state) => state.size);
  const canvas = useThree((state) => state.gl.domElement);
  const token = useLab((s) => s.ui.cameraResetToken);
  const structureVersion = useLab((s) => s.structureVersion);
  const selectedNeuronId = useLab((s) => s.selectedNeuronId);

  // Both ends of the orbit target are stored so the glide is a fixed interpolation in
  // time: an asymptotic per-frame lerp would settle at whatever speed the display runs
  // at, and a slow machine would never reach the framing the fit asked for.
  const glide = useRef<{ from: Vector3; to: Vector3; fromTarget: Vector3; target: Vector3; t0: number } | null>(
    null,
  );

  useEffect(() => {
    const neurons = useLab.getState().spec.neurons;
    const xs = neurons.map((neuron) => neuron.position[0]);
    const ys = neurons.map((neuron) => neuron.position[1]);
    const zs = neurons.map((neuron) => neuron.position[2]);
    const spread = (values: number[], fallback: number): number =>
      values.length ? Math.max(fallback, (Math.max(...values) - Math.min(...values)) / 2) : fallback;
    // Padding accounts for the neuron halo and the layer frames hanging above each
    // column, which live outside the raw coordinates. Kept deliberately tight: a
    // network this wide and short wastes half the frame if the camera stands back
    // for a comfortable fit, and a half-empty canvas reads as "nothing is happening".
    const halfWidth = spread(xs, 1.5) + 1.15;
    const halfHeight = spread(ys, 1.5) + 1.7;
    const depth = spread(zs, 0) + 1;
    const verticalFov = (camera.fov * Math.PI) / 180;
    const aspect = Math.max(0.5, size.width / Math.max(1, size.height));
    const tangent = Math.tan(verticalFov / 2);
    const inset = Math.min(0.4, Math.max(0, focusInset));
    // A panel floating over the right edge steals part of the frame: fit the network to
    // the space that is actually visible, then slide it into that space, so nothing has
    // to be read through a panel or lost off the edge.
    const usableAspect = Math.max(0.5, aspect * (1 - inset));
    const distance = Math.max(halfHeight / tangent, halfWidth / (tangent * usableAspect)) * 1.12 + 0.8 + depth;
    const shift = inset * distance * tangent * aspect;

    glide.current = {
      from: camera.position.clone(),
      to: new Vector3(shift, halfHeight * 0.3, distance),
      fromTarget: controlsRef.current?.target.clone() ?? new Vector3(),
      target: new Vector3(shift, 0, 0),
      t0: performance.now(),
    };
  }, [token, structureVersion, focusInset, camera, size.width, size.height, controlsRef]);

  // Selecting a neuron leans the orbit centre towards it — a nudge, not a jump, and it
  // stops after half a second so a manual pan is never pulled back later.
  useEffect(() => {
    if (!selectedNeuronId) return;
    const neuron = useLab.getState().spec.neurons.find((n) => n.id === selectedNeuronId);
    if (!neuron || glide.current) return;
    const controls = controlsRef.current;
    if (!controls) return;
    glide.current = {
      from: camera.position.clone(),
      to: camera.position.clone(),
      fromTarget: controls.target.clone(),
      target: new Vector3(...neuron.position),
      t0: performance.now(),
    };
  }, [selectedNeuronId, camera, controlsRef]);

  // Any real pointer or wheel input ends the animation immediately.
  useEffect(() => {
    const stop = (): void => {
      glide.current = null;
    };
    canvas.addEventListener('pointerdown', stop);
    canvas.addEventListener('wheel', stop, { passive: true });
    return () => {
      canvas.removeEventListener('pointerdown', stop);
      canvas.removeEventListener('wheel', stop);
    };
  }, [canvas]);

  useFrame(() => {
    const plan = glide.current;
    const controls = controlsRef.current;
    if (!plan || !controls) return;
    const k = Math.min(1, (performance.now() - plan.t0) / 520);
    const eased = 1 - Math.pow(1 - k, 3);
    camera.position.lerpVectors(plan.from, plan.to, eased);
    controls.target.lerpVectors(plan.fromTarget, plan.target, eased);
    controls.update();
    if (k >= 1) glide.current = null;
  });

  return (
    <OrbitControls
      ref={controlsRef}
      enabled={enabled}
      enablePan
      enableZoom
      enableRotate
      autoRotate={false}
      enableDamping
      dampingFactor={0.09}
      rotateSpeed={0.55}
      zoomSpeed={0.8}
      panSpeed={0.6}
      minDistance={3}
      maxDistance={90}
      minPolarAngle={0.12}
      maxPolarAngle={Math.PI - 0.12}
      makeDefault
    />
  );
}

interface DragSession {
  neuronId: string;
  /** Vector between the grabbed point and the neuron centre. */
  offset: Vector3;
  /** Depth of the grab, frozen at pointerdown so the drag plane never drifts. */
  anchor: Vector3;
  /** Latest pointer position in viewport coordinates. */
  pointer: { x: number; y: number };
}

type ControlsRef = React.RefObject<React.ComponentRef<typeof OrbitControls>>;

/**
 * Moves a neuron while the pointer is down.
 *
 * Instead of raycasting an invisible mesh (which competes with OrbitControls for
 * the same gesture) the camera direction defines a mathematical plane through the
 * point where the grab happened, and every frame the real pointer position is
 * projected onto it. The result is fed straight to the store, so the neuron
 * follows the cursor exactly at its original depth.
 */
function NeuronDragHandler({
  session,
  controlsRef,
  onMove,
}: {
  session: DragSession;
  controlsRef: ControlsRef;
  onMove: (neuronId: string, position: [number, number, number]) => void;
}) {
  const camera = useThree((state) => state.camera);
  const canvas = useThree((state) => state.gl.domElement);
  const raycaster = useMemo(() => new Raycaster(), []);
  const plane = useMemo(() => new Plane(), []);
  const hit = useMemo(() => new Vector3(), []);
  const normal = useMemo(() => new Vector3(), []);
  const pointer = useMemo(() => new Vector2(), []);
  const last = useRef<Vector3 | null>(null);

  useFrame(() => {
    if (controlsRef.current) controlsRef.current.enabled = false;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    pointer.set(
      ((session.pointer.x - rect.left) / rect.width) * 2 - 1,
      -((session.pointer.y - rect.top) / rect.height) * 2 + 1,
    );
    camera.getWorldDirection(normal);
    plane.setFromNormalAndCoplanarPoint(normal, session.anchor);
    raycaster.setFromCamera(pointer, camera);
    if (!raycaster.ray.intersectPlane(plane, hit)) return;

    const next = hit.sub(session.offset);
    if (last.current && last.current.distanceToSquared(next) < 1e-6) return;
    last.current = next.clone();
    onMove(session.neuronId, [
      Number(next.x.toFixed(3)),
      Number(next.y.toFixed(3)),
      Number(next.z.toFixed(3)),
    ]);
  });

  return null;
}

export interface WorkspaceProps {
  /** Optional overlay rendered inside the canvas container (toolbars, legends). */
  overlay?: React.ReactNode;
  className?: string;
  /**
   * Fraction of the canvas width covered by overlay panels on the right (0..0.4). The
   * default framing moves the network into the remaining space instead of hiding the
   * output layer behind them. Defaults to 0 — a centred, unobstructed canvas.
   */
  focusInset?: number;
}

/**
 * The interactive 3D workspace. Click a neuron to inspect it, click "connect" in
 * the inspector then click a target neuron to wire them, drag to reposition.
 */
export function Workspace({ overlay, className, focusInset = 0 }: WorkspaceProps) {
  const spec = useLab((s) => s.spec);
  const lastForward = useLab((s) => s.lastForward);
  const selectedNeuronId = useLab((s) => s.selectedNeuronId);
  const selectedConnectionId = useLab((s) => s.selectedConnectionId);
  const connectFromId = useLab((s) => s.connectFromId);
  const ui = useLab((s) => s.ui);

  const selectNeuron = useLab((s) => s.selectNeuron);
  const selectConnection = useLab((s) => s.selectConnection);
  const completeConnection = useLab((s) => s.completeConnection);
  const cancelConnection = useLab((s) => s.cancelConnection);
  const setNeuronPosition = useLab((s) => s.setNeuronPosition);
  const addNeuron = useLab((s) => s.addNeuron);
  const removeNeuron = useLab((s) => s.removeNeuron);
  const beginConnection = useLab((s) => s.beginConnection);

  const [drag, setDrag] = useState<DragSession | null>(null);
  const dragRef = useRef<DragSession | null>(null);
  dragRef.current = drag;
  const controlsRef = useRef<React.ComponentRef<typeof OrbitControls>>(null);
  const pointerRef = useRef({ x: 0, y: 0 });

  const layerIndex = useMemo(
    () => new Map(spec.layers.map((layer, index) => [layer.id, index])),
    [spec.layers],
  );
  const neuronById = useMemo(() => new Map(spec.neurons.map((n) => [n.id, n])), [spec.neurons]);

  // A layer may never end up empty, so the delete button on the neuron's own
  // action strip needs to know how many siblings it has.
  const layerSizes = useMemo(() => {
    const counts = new Map<string, number>();
    spec.neurons.forEach((neuron) => counts.set(neuron.layerId, (counts.get(neuron.layerId) ?? 0) + 1));
    return counts;
  }, [spec.neurons]);

  const handleAddSibling = useCallback(
    (neuronId: string) => {
      const neuron = useLab.getState().spec.neurons.find((n) => n.id === neuronId);
      if (neuron) addNeuron(neuron.layerId);
    },
    [addNeuron],
  );
  const handleConnectFrom = useCallback((neuronId: string) => beginConnection(neuronId), [beginConnection]);
  const handleDeleteNeuron = useCallback((neuronId: string) => removeNeuron(neuronId), [removeNeuron]);

  // Esc cancels wiring and dragging.
  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        cancelConnection();
        setDrag(null);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [cancelConnection]);

  useEffect(() => {
    const stop = (): void => {
      setDrag(null);
      if (controlsRef.current) controlsRef.current.enabled = true;
    };
    // Track the real cursor so a neuron drag keeps working even while OrbitControls
    // has captured the pointer, and hand it back to the camera on release.
    const move = (event: PointerEvent): void => {
      pointerRef.current = { x: event.clientX, y: event.clientY };
      const session = dragRef.current;
      if (session) session.pointer = pointerRef.current;
    };
    window.addEventListener('pointerup', stop);
    window.addEventListener('pointercancel', stop);
    window.addEventListener('pointermove', move);
    return () => {
      window.removeEventListener('pointerup', stop);
      window.removeEventListener('pointercancel', stop);
      window.removeEventListener('pointermove', move);
    };
  }, []);

  const handleNeuronPointerDown = useCallback(
    (neuronId: string, point: [number, number, number], client: [number, number]) => {
      const state = useLab.getState();
      if (state.connectFromId) {
        completeConnection(neuronId);
        return;
      }
      selectNeuron(neuronId);
      const neuron = state.spec.neurons.find((n) => n.id === neuronId);
      if (!neuron) return;
      const centre = new Vector3(...neuron.position);
      const grab = new Vector3(...point);
      // Disable the camera immediately: React state only reaches OrbitControls on
      // the next render, by which time it would already have started an orbit.
      if (controlsRef.current) controlsRef.current.enabled = false;
      pointerRef.current = { x: client[0], y: client[1] };
      setDrag({
        neuronId,
        offset: grab.clone().sub(centre),
        // The plane goes through the point under the cursor, not the centre, so the
        // first projected frame reproduces the neuron's position exactly (no jump).
        anchor: grab.clone(),
        pointer: { x: client[0], y: client[1] },
      });
    },
    [completeConnection, selectNeuron],
  );

  const connections = useMemo(
    () =>
      spec.connections.flatMap((connection) => {
        const from = neuronById.get(connection.from);
        const to = neuronById.get(connection.to);
        if (!from || !to) return [];
        return [{ connection, from, to }];
      }),
    [spec.connections, neuronById],
  );

  const supported = useMemo(() => hasWebGL(), []);

  const scene = (
    <Canvas
        dpr={[1, 1.75]}
        camera={{ position: [0, 2.4, 16], fov: 44, near: 0.1, far: 220 }}
        gl={{ antialias: true, alpha: false }}
        onPointerMissed={() => {
          if (useLab.getState().connectFromId) cancelConnection();
          selectNeuron(null);
          selectConnection(null);
        }}
      >
        {/* Environment: one graphite volume with depth fog, no skybox, no star field.
           Everything sits between two surfaces so the neurons stay the brightest thing. */}
        <color attach="background" args={[PALETTE.background]} />
        <fog attach="fog" args={[PALETTE.background, 26, 72]} />

        {/* Hemisphere + warm key + two-tone fills: this is what gives the metal rims and
           porcelain shells something to reflect without an environment map. */}
        <hemisphereLight args={[PALETTE.lightSky, PALETTE.lightGround, 0.55]} />
        <ambientLight intensity={0.22} color={PALETTE.text} />
        <directionalLight position={[6, 9, 7]} intensity={0.9} color={PALETTE.keyLight} />
        <pointLight position={[-9, 5, -6]} intensity={30} distance={42} color={PALETTE.input} />
        <pointLight position={[9, -4, 6]} intensity={22} distance={42} color={PALETTE.output} />

        {/* Workbench floor: fine cells, a heavier section line every 6th, fading into fog. */}
        <Grid
          position={[0, -5.4, 0]}
          args={[60, 60]}
          cellSize={1.1}
          cellThickness={0.6}
          cellColor={PALETTE.grid}
          sectionSize={6.6}
          sectionThickness={1}
          sectionColor={PALETTE.gridSection}
          fadeDistance={44}
          fadeStrength={2.4}
          infiniteGrid
        />

        <group>
          {connections.map(({ connection, from, to }) => (
            <ConnectionEdge
              key={connection.id}
              connection={connection}
              fromLabel={from.label}
              toLabel={to.label}
              from={from.position}
              to={to.position}
              selected={selectedConnectionId === connection.id}
              dimmed={
                Boolean(selectedNeuronId) &&
                selectedConnectionId !== connection.id &&
                connection.from !== selectedNeuronId &&
                connection.to !== selectedNeuronId
              }
              showWeight={ui.showWeightLabels && spec.connections.length <= 24}
              onSelect={selectConnection}
            />
          ))}

          {spec.neurons.map((neuron: NeuronSpec) => {
            const layer = spec.layers.find((l) => l.id === neuron.layerId);
            if (!layer) return null;
            return (
              <NeuronNode
                key={neuron.id}
                neuron={neuron}
                layer={layer}
                layerIndex={layerIndex.get(layer.id) ?? 0}
                state={lastForward?.states?.[neuron.id]}
                selected={selectedNeuronId === neuron.id}
                isConnectSource={connectFromId === neuron.id}
                showLabel={ui.showNeuronLabels && spec.neurons.length <= 40}
                showValue={ui.showActivationLabels}
                canDelete={(layerSizes.get(neuron.layerId) ?? 0) > 1}
                onPointerDown={handleNeuronPointerDown}
                onAddSibling={handleAddSibling}
                onConnectFrom={handleConnectFrom}
                onDeleteNeuron={handleDeleteNeuron}
              />
            );
          })}
        </group>

        <LayerPlates />
        <SignalFlow />
        <PulseDriver />
        <CameraController enabled={drag === null} controlsRef={controlsRef} focusInset={focusInset} />

        {drag && (
          <NeuronDragHandler
            session={drag}
            controlsRef={controlsRef}
            onMove={(neuronId: string, position: [number, number, number]) =>
              setNeuronPosition(neuronId, position)
            }
          />
        )}
      </Canvas>
  );

  return (
    <div className={`relative h-full w-full overflow-hidden ${className ?? ''}`}>
      {supported ? (
        <SceneBoundary>{scene}</SceneBoundary>
      ) : (
        <WorkspaceFallback reason="WebGL is disabled or unsupported by this browser." />
      )}

      {/* Vignette: pure CSS, but it is what makes the scene read as a lit volume. */}
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            `radial-gradient(125% 95% at 50% 42%, transparent 52%, rgb(${PALETTE.vignette} / 0.62) 100%)`,
        }}
      />

      {connectFromId && (
        <div className="pointer-events-auto absolute left-1/2 top-4 z-20 flex -translate-x-1/2 items-center gap-2 rounded-control border border-lab-gold/45 bg-lab-panel/95 px-3 py-2 text-[12px] text-lab-text shadow-lift">
          <span className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-lab-gold" />
          Wiring from{' '}
          <span className="font-mono text-lab-gold">
            {neuronById.get(connectFromId)?.label ?? connectFromId}
          </span>
          <span className="text-lab-muted">— click a target neuron, or press Esc</span>
          <button
            type="button"
            className="ml-1 inline-flex items-center gap-1 rounded border border-lab-border/70 px-1.5 py-0.5 text-[11px] text-lab-muted transition hover:border-lab-border-strong hover:text-lab-text"
            onClick={beginConnectionCancel(cancelConnection)}
          >
            <Icon name="close" size={10} />
            Cancel
          </button>
        </div>
      )}

      {overlay}
    </div>
  );
}

const beginConnectionCancel = (cancel: () => void) => (event: React.MouseEvent) => {
  event.stopPropagation();
  cancel();
};
