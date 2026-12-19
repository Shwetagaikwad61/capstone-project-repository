import { useState, useEffect, useRef } from "react";
import { MessageCircle, Send, X, Headphones } from "lucide-react";
import { api } from "./api";
const prompts = {
  "Refund status": "How do I check my refund status?",
  "Missing items": "What is your refund policy for wrong or missing items?",
  "Late delivery": "What should I do if my delivery is late?",
  "Cancellation policy": "Can I cancel my order?",
  "Payment issues": "What happens if payment failed but money was deducted?",
  "Account deletion": "How do I delete my account?",
};
const mask = (s) =>
  s.replace(/[\w.+-]+@[\w.-]+|(?:\+?\d[ ()-]*){7,}/g, "[hidden]");
export default function Chat({ open, setOpen }) {
  const [history, set] = useState([]),
    [busy, wait] = useState(false),
    [input, type] = useState("");
  const list = useRef();
  useEffect(() => {
    if (open) list.current.scrollTop = list.current.scrollHeight;
  }, [open, history, busy]);
  async function ask(q) {
    if (busy || !q.trim()) return;
    const question = mask(q.trim());
    set((h) => [...h, { question }]);
    type("");
    wait(true);
    try {
      const { answer, sources, refused } = await api("support/ask", {
        question,
      });
      set((h) => [...h, { answer: mask(answer), sources, refused }]);
    } catch {
      set((h) => [
        ...h,
        {
          answer:
            "Support is unavailable. Check the FastAPI connection and try again.",
        },
      ]);
    } finally {
      wait(false);
    }
  }
  return open ? (
    <aside role="dialog" aria-label="AI Support" className="chat">
      <header>
        <Headphones />
        <div>
          OrderWise AI Assistant
          <small>● {busy ? "Checking policies…" : "Ready to help"}</small>
        </div>
        <button aria-label="Close" onClick={() => setOpen(false)}>
          <X />
        </button>
      </header>
      <div ref={list} className="overflow-auto p-4" aria-live="polite">
        <p>Hi! How can I help you today?</p>
        {Object.keys(prompts).map((k) => (
          <button
            className="chip"
            disabled={busy}
            key={k}
            onClick={() => ask(prompts[k])}
          >
            {k}
          </button>
        ))}
        {history.map((m, i) => (
          <p key={i} className={m.question ? "mine" : ""}>
            {m.question || m.answer}
            {m.refused && <small>Outside available policy guidance</small>}
            {!!m.sources?.length && (
              <small>Policy · {m.sources.join(", ")}</small>
            )}
          </p>
        ))}
        {busy && <p className="animate-pulse">Typing …</p>}
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(input);
        }}
      >
        <input
          autoFocus
          placeholder="Type your question…"
          value={input}
          onChange={(e) => type(e.target.value)}
        />
        <button disabled={busy} aria-label="Send">
          <Send />
        </button>
      </form>
    </aside>
  ) : (
    <button
      className="float"
      aria-label="Open AI support"
      onClick={() => setOpen(true)}
    >
      <MessageCircle size={29} />
    </button>
  );
}
