import { memo, useMemo, useState } from 'react';
import { Html, Line } from '@react-three/drei';
import { Quaternion, Vector3 } from 'three';
import type { ConnectionSpec } from '../../engine';
import { mix, PALETTE, weightColor } from '../../lib/colors';

interface ConnectionEdgeProps {
  connection: ConnectionSpec;
  fromLabel: string;
  toLabel: string;
  from: [number, number, number];
  to: [number, number, number];
  selected: boolean;
  dimmed: boolean;
  showWeight: boolean;
  onSelect: (connectionId: string) => void;
}

const UP = new Vector3(0, 1, 0);

/**
 * A weighted connection. Hue is the sign (sage excites, burnt orange inhibits), thickness
 * and opacity are the magnitude, the cone is the direction the signal travels. Hovering or
 * selecting a wire lifts it out of the crowd and reveals its exact weight.
 */
function ConnectionEdgeBase({
  connection,
  fromLabel,
  toLabel,
  from,
  to,
  selected,
  dimmed,
  showWeight,
  onSelect,
}: ConnectionEdgeProps) {
  const [hovered, setHovered] = useState(false);

  const geometry = useMemo(() => {
    const start = new Vector3(...from);
    const end = new Vector3(...to);
    const direction = end.clone().sub(start);
    const length = direction.length() || 1;
    const shortened = direction.clone().normalize();
    return {
      points: [start, end],
      mid: start.clone().add(shortened.clone().multiplyScalar(length / 2)),
      // Cone geometry points along +Y, so rotate that axis onto the segment.
      rotation: new Quaternion().setFromUnitVectors(UP, shortened),
    };
  }, [from, to]);

  const base = weightColor(connection.weight);
  const magnitude = Math.min(1, Math.abs(connection.weight) / 4);
  const emphasised = selected || hovered;
  // A wire that is not part of the current focus must stay legible, not vanish.
  const color = selected ? PALETTE.selected : emphasised ? mix(base, PALETTE.selected, 0.35) : base;
  const opacity = dimmed ? 0.1 + magnitude * 0.14 : 0.4 + magnitude * 0.55 + (emphasised ? 0.3 : 0);
  const width = 0.9 + magnitude * 3 + (emphasised ? 1.3 : 0);

  return (
    <group>
      <Line
        points={geometry.points}
        color={color}
        lineWidth={width}
        transparent
        opacity={Math.min(1, opacity)}
        onClick={(event) => {
          event.stopPropagation();
          onSelect(connection.id);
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
      />

      {!dimmed && (
        <mesh position={geometry.mid} quaternion={geometry.rotation}>
          <coneGeometry args={[0.042 + magnitude * 0.026, 0.16 + magnitude * 0.08, 10]} />
          <meshBasicMaterial color={color} transparent opacity={emphasised ? 0.95 : 0.7} toneMapped={false} />
        </mesh>
      )}

      {(showWeight || emphasised) && (
        <Html center position={geometry.mid} zIndexRange={[15, 0]} className="pointer-events-none">
          <div
            className="whitespace-nowrap rounded-control border bg-lab-well/90 px-1 py-0.5 font-mono text-[9px] leading-none tabular-nums"
            style={{
              borderColor: `${color}55`,
              color: selected ? PALETTE.selected : color,
            }}
          >
            w {connection.weight.toFixed(3)}
            <span className="ml-1 text-lab-muted">
              {fromLabel}→{toLabel}
            </span>
          </div>
        </Html>
      )}
    </group>
  );
}

export const ConnectionEdge = memo(ConnectionEdgeBase);
