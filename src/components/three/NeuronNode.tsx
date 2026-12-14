import { memo, useMemo, useRef, useState } from 'react';
import { Billboard, Html } from '@react-three/drei';
import { useFrame } from '@react-three/fiber';
import { AdditiveBlending, DoubleSide, type Mesh, type MeshBasicMaterial, type MeshStandardMaterial } from 'three';
import type { LayerSpec, NeuronSpec, NeuronState } from '../../engine';
import { mix, neuronColor, normalizedActivation, PALETTE } from '../../lib/colors';
import { neuronPulse } from './pulse';
import { Icon, type IconName } from '../ui/icons';

interface NeuronNodeProps {
  neuron: NeuronSpec;
  layer: LayerSpec;
  layerIndex: number;
  state?: NeuronState;
  selected: boolean;
  isConnectSource: boolean;
  showLabel: boolean;
  showValue: boolean;
  /** False for the last neuron of a layer, which the engine refuses to delete. */
  canDelete: boolean;
  onPointerDown: (neuronId: string, point: [number, number, number], client: [number, number]) => void;
  onAddSibling: (neuronId: string) => void;
  onConnectFrom: (neuronId: string) => void;
  onDeleteNeuron: (neuronId: string) => void;
}

/**
 * One visual language, three finishes. Input neurons are matte porcelain (they only
 * receive), hidden neurons are machined graphite with a gold core (they process),
 * output neurons are smooth and warm (they decide). Every one of them carries the same
 * rim band so the silhouette stays constant across the workspace.
 */
const KIND_STYLE: Record<
  LayerSpec['kind'],
  { radius: number; roughness: number; metalness: number; emissive: number; rim: string; label: string }
> = {
  input: {
    radius: 0.4,
    roughness: 0.62,
    metalness: 0.08,
    emissive: 0.5,
    rim: PALETTE.input,
    label: 'text-lab-sage',
  },
  hidden: {
    radius: 0.36,
    roughness: 0.3,
    metalness: 0.55,
    emissive: 1,
    rim: PALETTE.neuronActive,
    label: 'text-lab-gold',
  },
  output: {
    radius: 0.46,
    roughness: 0.22,
    metalness: 0.34,
    emissive: 0.9,
    rim: PALETTE.output,
    label: 'text-lab-accent',
  },
};

/** One button of the floating action strip that appears above a selected neuron. */
function QuickAction({
  icon,
  title,
  tone = 'neutral',
  disabled = false,
  onClick,
}: {
  icon: IconName;
  title: string;
  tone?: 'neutral' | 'danger';
  disabled?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      title={title}
      aria-label={title}
      disabled={disabled}
      onClick={onClick}
      className={`grid h-[22px] w-[22px] place-items-center rounded-control border transition disabled:cursor-not-allowed disabled:opacity-35 ${
        tone === 'danger'
          ? 'border-lab-danger/40 bg-lab-danger/12 text-lab-danger hover:bg-lab-danger/25'
          : 'border-lab-border/70 bg-lab-well text-lab-dim hover:border-lab-accent/60 hover:text-lab-text'
      }`}
    >
      <Icon name={icon} size={12} />
    </button>
  );
}

/**
 * One neuron: a machined sphere whose emissive level and scale encode the real activation
 * of the last forward pass, a rim band, a cheap additive halo, a selection ring and a label.
 */
function NeuronNodeBase({
  neuron,
  layer,
  layerIndex,
  state,
  selected,
  isConnectSource,
  showLabel,
  showValue,
  canDelete,
  onPointerDown,
  onAddSibling,
  onConnectFrom,
  onDeleteNeuron,
}: NeuronNodeProps) {
  const core = useRef<Mesh>(null);
  const coreMaterial = useRef<MeshStandardMaterial>(null);
  const halo = useRef<Mesh>(null);
  const ring = useRef<Mesh>(null);
  const [hovered, setHovered] = useState(false);

  // Motion is damped, never snapped: one number chases its target every frame.
  const animated = useRef({ scale: 1, glow: 0.35 });

  const value = normalizedActivation(state);
  const style = KIND_STYLE[layer.kind];

  const color = useMemo(
    () => neuronColor(value, layer.kind),
    // Recompute only when the visual activation changes noticeably.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [Math.round(value * 100), layer.kind],
  );
  const rimColor = useMemo(
    () => mix(PALETTE.rim, style.rim, 0.25 + value * 0.75),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [Math.round(value * 20), layer.kind],
  );

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    const pulse = neuronPulse(layerIndex);
    const breathe = 1 + Math.sin(t * 1.5 + layerIndex * 0.9) * 0.012;
    const targetScale = (1 + value * 0.22 + pulse * 0.3 + (hovered ? 0.07 : 0) + (selected ? 0.09 : 0)) * breathe;
    const targetGlow = 0.18 + value * 1.05 + pulse * 0.7 + (hovered ? 0.2 : 0);

    const damped = animated.current;
    damped.scale += (targetScale - damped.scale) * 0.16;
    damped.glow += (targetGlow - damped.glow) * 0.14;

    if (core.current) core.current.scale.setScalar(damped.scale);
    if (coreMaterial.current) coreMaterial.current.emissiveIntensity = damped.glow * style.emissive;
    if (halo.current) {
      halo.current.scale.setScalar(damped.scale * (1.42 + pulse * 0.45));
      const material = halo.current.material as MeshBasicMaterial;
      material.opacity = 0.05 + value * 0.14 + pulse * 0.2 + (selected ? 0.06 : 0);
    }
    if (ring.current) ring.current.rotation.z = t * 0.5;
  });

  const radius = style.radius;

  return (
    <group position={neuron.position}>
      <mesh
        ref={core}
        onPointerDown={(event) => {
          // Stops other 3D objects from also catching the press. It cannot stop
          // OrbitControls, which listens on the canvas itself — the workspace
          // switches the controls off synchronously in its own handler.
          event.stopPropagation();
          onPointerDown(neuron.id, [event.point.x, event.point.y, event.point.z], [
            event.nativeEvent.clientX,
            event.nativeEvent.clientY,
          ]);
        }}
        onPointerOver={(event) => {
          event.stopPropagation();
          setHovered(true);
          document.body.style.cursor = 'pointer';
        }}
        onPointerOut={() => {
          setHovered(false);
          document.body.style.cursor = 'auto';
        }}
      >
        <sphereGeometry args={[radius, 32, 24]} />
        <meshStandardMaterial
          ref={coreMaterial}
          color={color}
          emissive={color}
          emissiveIntensity={0.35}
          roughness={style.roughness}
          metalness={style.metalness}
          toneMapped={false}
        />
      </mesh>

      {/* Machined rim band: the one silhouette detail shared by every neuron. */}
      <mesh rotation-x={Math.PI / 2}>
        <torusGeometry args={[radius * 1.18, 0.016, 3, 40]} />
        <meshStandardMaterial
          color={rimColor}
          roughness={0.35}
          metalness={0.75}
          emissive={rimColor}
          emissiveIntensity={0.25 + value * 0.5}
          toneMapped={false}
        />
      </mesh>

      {/* Cheap glow: an additive shell instead of a post-processing bloom pass. */}
      <mesh ref={halo}>
        <sphereGeometry args={[radius, 20, 16]} />
        <meshBasicMaterial
          color={selected ? PALETTE.selected : color}
          transparent
          opacity={0.12}
          blending={AdditiveBlending}
          depthWrite={false}
          side={DoubleSide}
          toneMapped={false}
        />
      </mesh>

      {(selected || isConnectSource) && (
        <Billboard>
          <mesh ref={ring}>
            <torusGeometry args={[radius * 1.62, 0.02, 4, 56]} />
            <meshBasicMaterial
              color={isConnectSource ? PALETTE.connectSource : PALETTE.selected}
              transparent
              opacity={0.92}
              toneMapped={false}
            />
          </mesh>
        </Billboard>
      )}

      {selected && !isConnectSource && (
        <Html center position={[0, radius * 2.5, 0]} zIndexRange={[30, 22]}>
          {/* The strip lives in the DOM overlay, so stop its events from reaching the
              canvas below — otherwise a press on the delete icon would also start a drag. */}
          <div
            className="flex items-center gap-1 rounded-control border border-lab-border bg-lab-panel/95 py-1 pl-1.5 pr-1 shadow-lift"
            onPointerDown={(event) => event.stopPropagation()}
            onClick={(event) => event.stopPropagation()}
          >
            <span className={`mr-0.5 font-mono text-[10px] uppercase tracking-[0.16em] ${style.label}`}>
              {neuron.label}
            </span>
            <QuickAction icon="plus" title={`Add a neuron to ${layer.name}`} onClick={() => onAddSibling(neuron.id)} />
            <QuickAction icon="wire" title={`Wire from ${neuron.label} — then click a target`} onClick={() => onConnectFrom(neuron.id)} />
            <QuickAction
              icon="trash"
              tone="danger"
              disabled={!canDelete}
              title={canDelete ? `Delete ${neuron.label}` : `${layer.name} must keep at least one neuron`}
              onClick={() => onDeleteNeuron(neuron.id)}
            />
          </div>
        </Html>
      )}

      {showLabel && (
        <Html center position={[0, -radius * 2.4, 0]} zIndexRange={[20, 0]} className="pointer-events-none">
          <div className="whitespace-nowrap rounded-control border border-lab-border/70 bg-lab-panel/95 px-1.5 py-0.5 font-mono text-[10px] leading-none tabular-nums text-lab-dim shadow-well">
            <span className={style.label}>{neuron.label}</span>
            {showValue && state ? <span className="ml-1 text-lab-text">{state.activation.toFixed(2)}</span> : null}
            {layer.kind !== 'input' && <span className="ml-1 text-lab-muted">b {neuron.bias.toFixed(2)}</span>}
          </div>
        </Html>
      )}
    </group>
  );
}

export const NeuronNode = memo(NeuronNodeBase);
