"""
Chat window for the LangGraph + Groq agent.
Keep this file in the same folder as agent.py, then run:  python agent_gui.py
"""

import threading
import tkinter as tk
from tkinter import scrolledtext

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import app  # the compiled LangGraph agent


class ChatWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.history = []  # full message history, so the agent remembers earlier turns

        root.title("LangGraph + Groq Calculator Agent")
        root.geometry("700x550")

        self.chat = scrolledtext.ScrolledText(
            root, wrap=tk.WORD, state="disabled", font=("Segoe UI", 11), padx=8, pady=8
        )
        self.chat.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 5))

        # Colours for different kinds of messages
        self.chat.tag_config("you", foreground="#0b5394", font=("Segoe UI", 11, "bold"))
        self.chat.tag_config("agent", foreground="#1b5e20")
        self.chat.tag_config("tool", foreground="#888888", font=("Consolas", 10, "italic"))
        self.chat.tag_config("error", foreground="#b00020")

        bottom = tk.Frame(root)
        bottom.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.entry = tk.Entry(bottom, font=("Segoe UI", 12))
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6)
        self.entry.bind("<Return>", lambda e: self.send())
        self.entry.focus_set()

        self.button = tk.Button(bottom, text="Send", font=("Segoe UI", 11), command=self.send, width=10)
        self.button.pack(side=tk.LEFT, padx=(8, 0))

        self.append("Agent", "Hi! Ask me anything, including math problems.\n", "agent")

    # -- helpers ------------------------------------------------------------
    def append(self, who: str, text: str, tag: str):
        self.chat.config(state="normal")
        self.chat.insert(tk.END, f"{who}: ", tag)
        self.chat.insert(tk.END, f"{text}\n\n", tag if tag != "you" else None)
        self.chat.config(state="disabled")
        self.chat.see(tk.END)

    def set_busy(self, busy: bool):
        state = "disabled" if busy else "normal"
        self.entry.config(state=state)
        self.button.config(state=state)
        if not busy:
            self.entry.focus_set()

    # -- sending ------------------------------------------------------------
    def send(self):
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, tk.END)
        self.append("You", text, "you")
        self.set_busy(True)
        # Run the agent in a background thread so the window doesn't freeze
        threading.Thread(target=self.run_agent, args=(text,), daemon=True).start()

    def run_agent(self, text: str):
        try:
            old_len = len(self.history)
            result = app.invoke({"messages": self.history + [HumanMessage(content=text)]})
            self.history = result["messages"]
            new_msgs = self.history[old_len + 1:]  # skip the human message we already showed
            self.root.after(0, self.show_messages, new_msgs)
        except Exception as e:
            self.root.after(0, self.show_error, str(e))

    def show_messages(self, messages):
        for m in messages:
            if isinstance(m, AIMessage):
                for call in m.tool_calls or []:
                    self.append("Tool call", f"{call['name']}({call['args']})", "tool")
                if m.content:
                    self.append("Agent", m.content, "agent")
            elif isinstance(m, ToolMessage):
                self.append("Tool result", str(m.content), "tool")
        self.set_busy(False)

    def show_error(self, msg: str):
        self.append("Error", msg, "error")
        self.set_busy(False)


if __name__ == "__main__":
    root = tk.Tk()
    ChatWindow(root)
    root.mainloop()
