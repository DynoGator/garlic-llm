import { GarlicError, getBootstrap, getHealth } from "@/lib/garlic/client";
import { explainFetchError, normalizeBase } from "@/lib/garlic/format";
import { useGarlic } from "@/lib/garlic/store";
import type { Bootstrap } from "@/lib/garlic/types";

export async function probeHub(): Promise<void> {
  const state = useGarlic.getState();
  state.setLink("probing", "");
  let origin = state.baseUrl;
  try {
    origin = normalizeBase(state.baseUrl);
    if (origin !== state.baseUrl) useGarlic.getState().setBaseUrl(origin);
  } catch (error) {
    useGarlic.getState().setLink("bench", error instanceof Error ? error.message : "Bad hub address.");
    return;
  }

  try {
    const health = await getHealth(origin);
    try {
      const boot = await getBootstrap(origin, useGarlic.getState().token);
      if (health.ps4) boot.ps4 = { ...boot.ps4, ...health.ps4 };
      useGarlic.getState().setBootstrap(boot);
      useGarlic.getState().setLink("live", "");
      if (useGarlic.getState().route === "grok") {
        // leave an explicit escalation override in place
      }
    } catch (error) {
      if (error instanceof GarlicError && error.status === 401) {
        useGarlic.getState().setBootstrap(healthBootstrap(health.version, health.ps4));
        useGarlic.getState().setLink("auth", error.message);
        return;
      }
      throw error;
    }
  } catch (error) {
    if (error instanceof GarlicError && error.status === 401) {
      useGarlic.getState().setLink("auth", error.message);
      return;
    }
    useGarlic.getState().setBootstrap(null);
    useGarlic.getState().setLink("bench", explainFetchError(error));
  }
}

function healthBootstrap(version: string | undefined, ps4: Bootstrap["ps4"] | undefined): Bootstrap {
  return {
    ok: true,
    hub: {
      name: "garlic-llm-control-plane",
      version: version ?? "",
      api_version: "1",
      auth_required: true,
      auth_header: "X-Garlic-Token",
    },
    platform: {
      host_arch: "unknown",
      distro: "",
      is_raspberry_pi: false,
      voice_backend_mode: "unknown",
    },
    ps4: ps4 ?? { online: false },
    modes: [
      { id: "chat", label: "Chat" },
      { id: "forge_code", label: "FORGE-CODE" },
    ],
    voice: { enabled: false, online: false, ready: false },
  };
}
