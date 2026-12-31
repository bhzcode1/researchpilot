import type { Metadata } from "next";
import "./globals.css";
import "./reference.css";

export const metadata: Metadata = {
  title: "ResearchPilot — RAG Research Assistant",
  description:
    "Index PDFs, web pages, GitHub repos, and YouTube transcripts. Ask questions and get citation-grounded reports from hybrid RAG retrieval.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="dark" suppressHydrationWarning>
      <body>{children}</body>
    </html>
  );
}
