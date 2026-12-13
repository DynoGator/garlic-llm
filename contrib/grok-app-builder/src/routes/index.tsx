import { createFileRoute } from "@tanstack/react-router";
import { Shell } from "@/components/garlic/shell";

export const Route = createFileRoute("/")({ component: Home });

function Home() {
  return (
    <main className="min-h-full w-full bg-bg text-fg">
      <Shell />
    </main>
  );
}
