export function MessageBody({ text }: { text: string }) {
  const blocks = text.split("```");
  return (
    <div className="space-y-2">
      {blocks.map((block, index) => {
        if (index % 2 === 1) {
          const splitAt = block.indexOf("\n");
          const code = splitAt === -1 ? block : block.slice(splitAt + 1);
          return (
            <pre
              key={index}
              className="overflow-x-auto rounded-md border border-line bg-bg p-3 font-mono text-sm leading-relaxed text-primary"
            >
              <code>{code.replace(/\n$/, "")}</code>
            </pre>
          );
        }
        if (!block) return null;
        return (
          <p key={index} className="whitespace-pre-wrap text-pretty leading-relaxed">
            {block}
          </p>
        );
      })}
    </div>
  );
}
