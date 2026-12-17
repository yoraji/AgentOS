export function JsonViewer({ value, maxHeight }: { value: unknown; maxHeight?: number }) {
  let text: string;
  try {
    text = JSON.stringify(value, null, 2);
  } catch {
    text = String(value);
  }
  return (
    <pre className="json-block" style={maxHeight ? { maxHeight } : undefined}>
      {text}
    </pre>
  );
}
