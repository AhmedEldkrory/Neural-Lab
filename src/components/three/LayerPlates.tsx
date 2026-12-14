import { useMemo } from 'react';
import { Html, Line } from '@react-three/drei';
import { Vector3 } from 'three';
import { useLab } from '../../store/labStore';
import { PALETTE } from '../../lib/colors';

interface Plate {
  id: string;
  name: string;
  kind: 'input' | 'hidden' | 'output';
  x: number;
  z: number;
  top: number;
  bottom: number;
  front: number;
  back: number;
  count: number;
  activation: string | null;
}

/** Input → hidden → output also reads as cool → neutral → warm, same order as the wires. */
const KIND_COLOR: Record<Plate['kind'], string> = {
  input: PALETTE.input,
  hidden: PALETTE.neuronActive,
  output: PALETTE.output,
};

const KIND_LABEL: Record<Plate['kind'], string> = {
  input: 'text-lab-sage',
  hidden: 'text-lab-gold',
  output: 'text-lab-accent',
};

/**
 * One technical frame per layer, plus a floating name plate above it, so the workspace
 * reads as "Input → Hidden 1 → Output" columns instead of a cloud of spheres. The frame is
 * drawn in the plane of the layer, which makes the depth of a spread-out network legible.
 */
export function LayerPlates() {
  const spec = useLab((s) => s.spec);

  const plates = useMemo<Plate[]>(() => {
    return spec.layers.map((layer) => {
      const members = spec.neurons.filter((n) => n.layerId === layer.id);
      const ys = members.map((n) => n.position[1]);
      const zs = members.map((n) => n.position[2]);
      const first = members[0];
      return {
        id: layer.id,
        name: layer.name,
        kind: layer.kind,
        x: first ? first.position[0] : 0,
        z: first ? first.position[2] : 0,
        top: ys.length ? Math.max(...ys) : 0,
        bottom: ys.length ? Math.min(...ys) : 0,
        front: zs.length ? Math.max(...zs) : 0,
        back: zs.length ? Math.min(...zs) : 0,
        count: members.length,
        activation: layer.kind === 'input' ? null : (first?.activation ?? null),
      };
    });
  }, [spec]);

  return (
    <group>
      {plates.map((plate) => {
        const color = KIND_COLOR[plate.kind];
        const halfDepth = Math.max(0.75, (plate.front - plate.back) / 2 + 0.55);
        const centreZ = (plate.front + plate.back) / 2;
        const top = plate.top + 0.85;
        const bottom = plate.bottom - 0.85;
        const corners = [
          new Vector3(plate.x, bottom, centreZ - halfDepth),
          new Vector3(plate.x, bottom, centreZ + halfDepth),
          new Vector3(plate.x, top, centreZ + halfDepth),
          new Vector3(plate.x, top, centreZ - halfDepth),
          new Vector3(plate.x, bottom, centreZ - halfDepth),
        ];
        return (
          <group key={plate.id}>
            {/* Hairline frame + a barely-there fill: a slide in a mount, not a wall. */}
            <Line points={corners} color={color} lineWidth={1} transparent opacity={0.16} />
            <mesh
              position={[plate.x, (top + bottom) / 2, centreZ]}
              rotation={[0, Math.PI / 2, 0]}
              renderOrder={-1}
            >
              <planeGeometry args={[halfDepth * 2, top - bottom]} />
              <meshBasicMaterial
                color={color}
                transparent
                opacity={0.028}
                depthWrite={false}
                side={2 /* DoubleSide */}
                toneMapped={false}
              />
            </mesh>

            {/* Vertical spine through the column, keeps the eye on the layer axis. */}
            <Line
              points={[
                new Vector3(plate.x, bottom, plate.z),
                new Vector3(plate.x, top, plate.z),
              ]}
              color={color}
              lineWidth={1}
              transparent
              opacity={0.2}
            />

            <Html
              center
              position={[plate.x, top + 0.72, plate.z]}
              zIndexRange={[25, 0]}
              className="pointer-events-none"
            >
              <div className="whitespace-nowrap rounded-control border border-lab-border/70 bg-lab-panel/95 px-2 py-1 text-center shadow-well">
                <div
                  className={`font-mono text-[9.5px] font-medium uppercase tracking-[0.18em] ${KIND_LABEL[plate.kind]}`}
                >
                  {plate.name}
                </div>
                <div className="mt-px font-mono text-[9px] tabular-nums text-lab-muted">
                  {plate.count} neuron{plate.count === 1 ? '' : 's'}
                  {plate.activation ? ` · ${plate.activation}` : ''}
                </div>
              </div>
            </Html>
          </group>
        );
      })}
    </group>
  );
}
