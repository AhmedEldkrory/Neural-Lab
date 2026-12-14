import { useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { Color, InstancedMesh, Object3D, Vector3 } from 'three';
import { useLab } from '../../store/labStore';
import { PALETTE } from '../../lib/colors';
import { connectionProgress, pulseActive, pulseState } from './pulse';

const dummy = new Object3D();
const tint = new Color();
const hot = new Color(PALETTE.neuronHot);
const hidden = new Color(PALETTE.background);
const positiveTint = new Color(PALETTE.positive);
const negativeTint = new Color(PALETTE.negative);

interface EdgeGeometry {
  fromId: string;
  start: Vector3;
  end: Vector3;
  layerIndex: number;
  weight: number;
}

/**
 * Signal particles: a single instanced mesh for the whole graph, so every
 * travelling pulse costs no extra draw call. Each particle rides its connection
 * when the forward-pass wave reaches the layer it leaves from. The spark is the
 * wire's own hue (sage / burnt orange) blown out towards hot ivory as the signal
 * it carries gets stronger — the brightest thing on screen is real activity.
 */
export function SignalFlow() {
  const mesh = useRef<InstancedMesh>(null);
  const spec = useLab((s) => s.spec);
  const edges = useMemo<EdgeGeometry[]>(() => {
    const layerIndex = new Map(spec.layers.map((l, i) => [l.id, i]));
    const neuronLayer = new Map(
      spec.neurons.map((n) => [n.id, layerIndex.get(n.layerId) ?? 0]),
    );
    const neuronPos = new Map(spec.neurons.map((n) => [n.id, new Vector3(...n.position)]));
    return spec.connections.flatMap((c) => {
      const start = neuronPos.get(c.from);
      const end = neuronPos.get(c.to);
      if (!start || !end) return [];
      return [
        {
          fromId: c.from,
          start,
          end,
          layerIndex: neuronLayer.get(c.from) ?? 0,
          weight: c.weight,
        },
      ];
    });
  }, [spec]);

  const count = Math.max(1, edges.length);

  useFrame(() => {
    const instance = mesh.current;
    if (!instance) return;
    const state = useLab.getState();
    const show = state.ui.showParticles && pulseActive();
    const activations = state.lastForward?.activations;

    for (let i = 0; i < edges.length; i += 1) {
      const edge = edges[i];
      const progress = show ? connectionProgress(edge.layerIndex) : -1;
      const signal = Math.abs(activations?.[edge.fromId] ?? 0);

      if (progress < 0 || progress > 1.02) {
        dummy.position.set(0, -9999, 0);
        dummy.scale.setScalar(0.0001);
        tint.copy(hidden);
      } else {
        dummy.position.copy(edge.start).lerp(edge.end, Math.min(1, progress));
        const fade = Math.sin(Math.PI * Math.min(1, Math.max(0, progress)));
        dummy.scale.setScalar(0.042 + Math.min(1, signal) * 0.07 * (0.35 + fade * 0.65));
        tint.copy(edge.weight >= 0 ? positiveTint : negativeTint);
        tint.lerp(hot, Math.min(1, signal) * 0.55).multiplyScalar(0.35 + Math.min(1, signal) * 0.8);
      }
      dummy.updateMatrix();
      instance.setMatrixAt(i, dummy.matrix);
      instance.setColorAt(i, tint);
    }

    instance.count = show ? edges.length : 0;
    instance.visible = show && edges.length > 0;
    instance.instanceMatrix.needsUpdate = true;
    if (instance.instanceColor) instance.instanceColor.needsUpdate = true;
  });

  pulseState.layers = Math.max(1, spec.layers.length);

  return (
    <instancedMesh
      ref={mesh}
      args={[undefined, undefined, count]}
      key={count}
      frustumCulled={false}
    >
      <sphereGeometry args={[1, 10, 10]} />
      <meshBasicMaterial toneMapped={false} depthWrite={false} />
    </instancedMesh>
  );
}
