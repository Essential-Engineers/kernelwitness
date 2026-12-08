import type { ReactNode } from "react";

/** A titled block on the bench: header row with an optional right-hand summary, then the body. */
export function Panel({ title, meta, className, children }: { title: string; meta?: ReactNode; className?: string; children: ReactNode }) {
  const id = "p-" + title.toLowerCase().replace(/[^a-z]+/g, "-");
  return (
    <section className={"panel" + (className ? " " + className : "")} aria-labelledby={id}>
      <header className="panel-h"><h3 id={id}>{title}</h3>{meta != null && <span className="panel-meta">{meta}</span>}</header>
      <div className="panel-b">{children}</div>
    </section>
  );
}
