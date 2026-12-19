import type { Metadata } from "next";
import "./globals.css";
import "./blueprint.css";

export const metadata: Metadata = {
  title: "VISTA — Visual Anomaly Detection",
  description: "Inspection industrielle et comparaison de modèles de détection d’anomalies.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="fr"><body>{children}</body></html>;
}
