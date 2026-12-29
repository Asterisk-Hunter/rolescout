import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RoleScout — AI Career Agent & Hybrid Job Search",
  description:
    "Tool-using career agent with hybrid BM25 + pgvector RRF search, persistent memory, structured Pydantic outputs, and automated evals.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
