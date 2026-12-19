"use client";

import { useEffect, useRef, useState } from "react";
import { Activity, ArrowRight, ArrowUpRight, BarChart3, BookOpen, Check, CheckCircle2, ChevronRight, Clock3, Cpu, Download, ExternalLink, FileImage, FlaskConical, ImagePlus, Layers, Loader2, Menu, RefreshCw, ScanLine, Search, ShieldCheck, SlidersHorizontal, Target, Upload, X, AlertTriangle, Moon, Sun } from "lucide-react";
import InspectionImage from "./InspectionImage";
import { api, Catalog, Details, Example, Metric, metricLabels, ModelName, modelLabels, number, Prediction, Results } from "@/lib/types";

type View = "inspection" | "results" | "models";
const names: ModelName[] = ["isolation_forest", "one_class_svm", "local_similarity"];
const metrics: Metric[] = ["auroc", "precision", "recall", "f1"];
const profileLabels: Record<string, string> = { baseline: "HOG + LBP", sobel: "Sobel + HOG + LBP", hybrid: "Textures & couleur", grid: "Texture et mailles locales", grid_edges: "Texture et mailles, bords inclus", local: "ResNet18 · analyse par zones", resnet18: "ResNet18 · image entière", resnet18_local: "ResNet18 · écarts locaux" };
const collectionLabels: Record<string, string> = { baseline: "Baseline", refined: "Validation synthétique", resnet: "Classiques + ResNet18", grid: "Grille · Analyse locale", local: "Analyse locale" };
const categoryLabels: Record<string, string> = { bottle: "Bouteille", cable: "Câble", capsule: "Capsule", carpet: "Tapis", grid: "Grille", hazelnut: "Noisette", leather: "Cuir", metal_nut: "Écrou", pill: "Comprimé", screw: "Vis", tile: "Carrelage", toothbrush: "Brosse à dents", transistor: "Transistor", wood: "Bois", zipper: "Fermeture éclair" };

function summarizeInspection(prediction: Prediction, example: Example | null) {
  const decisions = Object.values(prediction.models);
  const flagged = decisions.filter(decision => decision.label === 1).length;
  if (example?.label === 1 && flagged === 0) {
    return { alert: true, title: "Défaut manqué", description: "MVTec indique un défaut sur cet exemple. Le score de chaque modèle est resté sous son seuil d’alerte." };
  }
  if (example?.label === 0 && flagged > 0) {
    return { alert: true, title: "Fausse alerte", description: "MVTec classe cet exemple parmi les pièces normales. L’inspection a signalé une anomalie." };
  }
  if (decisions.length === 1) {
    return { alert: flagged > 0, title: flagged ? "Anomalie signalée" : "Aucune anomalie détectée",
      description: flagged ? "L’écart aux images normales dépasse le seuil." : "L’écart mesuré reste sous le seuil d’alerte." };
  }
  if (flagged > 0 && flagged < decisions.length) {
    return { alert: true, title: "Vérification recommandée", description: "Un modèle signale une anomalie. Examinez la pièce visuellement." };
  }
  return { alert: flagged > 0, title: flagged ? "Anomalie signalée" : "Aucune anomalie détectée", description: flagged > 0 ? "Les deux modèles signalent une anomalie." : "Aucun des deux scores ne dépasse le seuil d’alerte de son modèle." };
}

export default function Page() {
  const [view, setView] = useState<View>("inspection");
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [collection, setCollection] = useState("local");
  const [category, setCategory] = useState("bottle");
  const [results, setResults] = useState<Results | null>(null);
  const [details, setDetails] = useState<Details | null>(null);
  const [examples, setExamples] = useState<Example[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [example, setExample] = useState<Example | null>(null);
  const [fileUrl, setFileUrl] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [analysisError, setAnalysisError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [draggingFile, setDraggingFile] = useState(false);
  const [help, setHelp] = useState(false);
  const [mobileNav, setMobileNav] = useState(false);
  const uploadRef = useRef<HTMLInputElement>(null);
  const analysisController = useRef<AbortController | null>(null);
  const sequence = useRef(0);
  const selectedCollection = catalog?.collections.find(c => c.id === collection);
  const generalCollection = catalog?.collections.find(c => c.id === "local") ?? catalog?.collections.find(c => c.id === "refined") ?? catalog?.collections.find(c => c.id === "baseline");
  const categoryOptions = collection === "grid"
    ? Array.from(new Set([...(generalCollection?.categories || []), "grid"]))
    : selectedCollection?.categories ?? [category];
  const preview = example?.url || fileUrl;
  const filename = example?.filename || file?.name || "";
  const inspectionSummary = prediction && summarizeInspection(prediction, example);
  const mlflowUrl = selectedCollection?.tracking ? `${catalog?.mlflow_url}/#/experiments/${selectedCollection.tracking.experiment_id}` : catalog?.mlflow_url || "http://127.0.0.1:5000";

  useEffect(() => {
    try {
      if (localStorage.getItem("vista-theme") === "dark") {
        setTheme("dark"); document.documentElement.dataset.theme = "dark";
      }
    } catch {}
  }, []);

  function toggleTheme() {
    const next = theme === "light" ? "dark" : "light";
    setTheme(next); document.documentElement.dataset.theme = next;
    try { localStorage.setItem("vista-theme", next); } catch {}
  }

  useEffect(() => {
    const controller = new AbortController();
    api<Catalog>("/api/catalog", { signal: controller.signal }).then(data => {
      setCatalog(data); setError("");
      if (data.collections.length) setCollection(previous => data.collections.some(c => c.id === previous) ? previous : data.collections.find(c => c.id === "refined")?.id ?? data.collections[0].id);
    }).catch(e => { if (!controller.signal.aborted) setError(e.message); });
    return () => controller.abort();
  }, [refresh]);

  useEffect(() => {
    if (!catalog?.collections.some(c => c.id === collection && c.categories.includes(category))) return;
    const controller = new AbortController();
    setDetails(null); setResults(null); setExamples([]); setError("");
    Promise.all([
      api<Results>(`/api/results/${collection}`, { signal: controller.signal }),
      api<Details>(`/api/models/${collection}/${category}`, { signal: controller.signal }),
      api<{ images: Example[] }>(`/api/examples/${category}`, { signal: controller.signal }),
    ]).then(([report, model, gallery]) => { setResults(report); setDetails(model); setExamples(gallery.images); })
      .catch(e => { if (!controller.signal.aborted) setError(e.message); });
    return () => controller.abort();
  }, [collection, category, refresh, catalog]);

  useEffect(() => {
    if (!file) { setFileUrl(""); return; }
    // Decode TIFF locally through the same OpenCV reader used by the detector.
    const controller = new AbortController();
    let url = "";
    setFileUrl("");
    async function prepare(input: File) {
      let preview: Blob = input;
      if (/\.tiff?$/i.test(input.name)) {
        const form = new FormData();
        form.set("image", input);
        const response = await fetch("/api/preview", { method: "POST", body: form, signal: controller.signal });
        if (!response.ok) throw new Error("Aperçu TIFF indisponible. Vérifiez le format de l’image.");
        preview = await response.blob();
      }
      if (!controller.signal.aborted) {
        url = URL.createObjectURL(preview);
        setFileUrl(url);
      }
    }
    prepare(file).catch(error => { if (!controller.signal.aborted) setAnalysisError(error.message); });
    return () => { controller.abort(); if (url) URL.revokeObjectURL(url); };
  }, [file]);

  useEffect(() => {
    sequence.current += 1; analysisController.current?.abort();
    setPrediction(null); setAnalysisError(""); setBusy(false);
  }, [collection, category, file, example]);

  useEffect(() => {
    if (!help) return;
    const close = (event: KeyboardEvent) => { if (event.key === "Escape") setHelp(false); };
    window.addEventListener("keydown", close); return () => window.removeEventListener("keydown", close);
  }, [help]);

  function chooseFile(input?: File) {
    if (!input) return;
    if (input.size > 10 * 1024 * 1024) { setAnalysisError("L’image dépasse la limite de 10 Mo."); return; }
    if (!/\.(png|jpe?g|bmp|tiff?)$/i.test(input.name)) { setAnalysisError("Choisissez un fichier PNG, JPEG, BMP ou TIFF."); return; }
    setFile(input); setExample(null);
  }

  async function analyse() {
    if (!file && !example) return;
    const id = ++sequence.current;
    const controller = new AbortController(); analysisController.current = controller;
    setBusy(true); setPrediction(null); setAnalysisError("");
    try {
      let image: Blob | File = file!;
      if (example) { const response = await fetch(example.url, { signal: controller.signal }); if (!response.ok) throw new Error("Impossible de charger l’exemple."); image = await response.blob(); }
      const form = new FormData(); form.set("collection", collection); form.set("category", category); form.set("image", image, filename);
      const result = await api<Prediction>("/api/predict", { method: "POST", body: form, signal: controller.signal });
      if (id === sequence.current) setPrediction(result);
    } catch (e) { if (!controller.signal.aborted && id === sequence.current) setAnalysisError(e instanceof Error ? e.message : "L’analyse a échoué."); }
    finally { if (id === sequence.current) setBusy(false); }
  }

  function exportResult() {
    if (!prediction) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify({ filename, ...prediction }, null, 2)], { type: "application/json" }));
    const anchor = document.createElement("a"); anchor.href = url; anchor.download = `inspection-${category}.json`; anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function navigate(next: View) { setView(next); setMobileNav(false); }
  function changeCategory(next: string) { setCategory(next); setExample(null); }
  function selectCategory(next: string) {
    if (next === "grid" && catalog?.collections.some(c => c.id === "grid" && c.categories.includes(next))) {
      setCollection("grid");
    } else if (collection === "grid" && generalCollection?.categories.includes(next)) {
      setCollection(generalCollection.id);
    }
    changeCategory(next);
  }
  const nav = <>
    <div className="brand"><span className="brand-mark"><ScanLine size={25} /></span><div>VISTA<span>VISUAL ANOMALY DETECTION</span></div></div>
    <p className="nav-label">ESPACE DE TRAVAIL</p>
    <nav aria-label="Navigation principale">
      {([{ id: "inspection", label: "Inspection", icon: ScanLine }, { id: "results", label: "Résultats", icon: BarChart3 }, { id: "models", label: "Modèles & suivi", icon: Layers }] as const).map(item => <button key={item.id} onClick={() => navigate(item.id)} className={`nav-item ${view === item.id ? "active" : ""}`} aria-current={view === item.id ? "page" : undefined}><item.icon size={19} /><span>{item.label}</span>{view === item.id && <ChevronRight size={16} />}</button>)}
    </nav>
    <div className="sidebar-note" aria-hidden="true"><div className="rail-target" /></div>
    <div className="sidebar-bottom"><button className="nav-item" onClick={() => { setHelp(true); setMobileNav(false); }}><BookOpen size={18} /> Comprendre le projet <ArrowUpRight size={15} /></button><div className="workspace"><div className="avatar">CV</div><div>Projet universitaire<span>Computer Vision · MVTec AD</span></div></div></div>
  </>;

  return <div className="app-shell">
    <aside className={`sidebar ${mobileNav ? "is-open" : ""}`}>{nav}</aside>
    {mobileNav && <button className="nav-backdrop" aria-label="Fermer le menu" onClick={() => setMobileNav(false)} />}
    <div className="main-shell">
      <header className="topbar"><div className="breadcrumb"><button className="icon-button mobile-menu" aria-label="Ouvrir le menu" onClick={() => setMobileNav(true)}><Menu size={20} /></button><span>Espace de travail</span><ChevronRight size={14} /><strong>{view === "inspection" ? "Inspection" : view === "results" ? "Résultats" : "Modèles & suivi"}</strong></div><div className="top-actions"><button className="icon-button theme-toggle" aria-pressed={theme === "dark"} title={theme === "light" ? "Passer en mode sombre" : "Passer en mode clair"} aria-label={theme === "light" ? "Passer en mode sombre" : "Passer en mode clair"} onClick={toggleTheme}>{theme === "light" ? <Moon size={18} /> : <Sun size={18} />}</button><span className={`api-status ${catalog && !error ? "online" : ""}`}><i />{catalog && !error ? "API connectée" : error ? "Connexion interrompue" : "Connexion…"}</span><button className="icon-button" title="Actualiser les données" aria-label="Actualiser les données" onClick={() => setRefresh(n => n + 1)}><RefreshCw size={17} /></button><a className="mlflow-link" href={mlflowUrl} target="_blank" rel="noreferrer"><FlaskConical size={16} /> MLflow <ArrowUpRight size={15} /></a></div></header>
      <main>
        <div className="page-heading"><div><h1>{view === "inspection" ? "Inspection visuelle" : view === "results" ? "Analyse des performances" : "Modèles et traçabilité"}</h1><p>{view === "inspection" ? "Analysez une pièce et consultez le résultat de son inspection." : view === "results" ? "Explorez les métriques mesurées sur les 15 catégories industrielles." : "Retrouvez les réglages, les seuils et la traçabilité de chaque catégorie."}</p></div><span className="dataset-pill"><Layers size={14} /> MVTec AD</span></div>
        {error && <div role="alert" className="error-banner"><AlertTriangle size={18} /><span>{error}</span><button onClick={() => setRefresh(n => n + 1)}>Réessayer</button></div>}
        {catalog && !catalog.collections.length && <div className="empty-panel">Aucun modèle disponible. Exécutez le pipeline d’entraînement pour commencer.</div>}
        <section className="summary-strip" aria-label="Vue d’ensemble"><Stat icon={<Layers size={20} />} value={catalog?.category_count} label="catégories industrielles" /><Stat icon={<Cpu size={20} />} value={catalog?.total_models} label="modèles disponibles" /><Stat icon={<Target size={20} />} value={results?.summary.n_test} label="images de test évaluées" /><div className="strip-note"><ShieldCheck size={21} /><div>Apprentissage sur le normal<span>Seuils figés à l’inférence</span></div></div></section>
        <div className="config-bar"><div className="collection-picker" role="group" aria-label="Collection de modèles">{catalog?.collections.map(c => <button key={c.id} aria-pressed={collection === c.id} className={collection === c.id ? "selected" : ""} onClick={() => { setCollection(c.id); if (!c.categories.includes(category)) changeCategory(c.categories[0]); }}><span className={`collection-dot ${c.id}`} />{c.label}</button>)}</div><label className="category-picker"><SlidersHorizontal size={16} /><span>Catégorie</span><select aria-label="Catégorie industrielle" value={category} onChange={e => selectCategory(e.target.value)}>{categoryOptions.map(c => <option key={c} value={c}>{categoryLabels[c] || c} · {c}</option>)}</select></label></div>

        {view === "inspection" && <>
          <div className="inspection-grid">
            <section className="panel image-panel"><div className="panel-heading"><div><FileImage className="panel-icon" size={18} aria-hidden="true" /><h2>Image à inspecter</h2></div><span className="subtle-label">PNG, JPG, BMP, TIFF · 10 Mo max.</span></div>
              <input ref={uploadRef} type="file" accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff" className="hidden-input" aria-label="Importer une image" onChange={e => { chooseFile(e.target.files?.[0]); e.target.value = ""; }} />
              {preview ? <div className="preview-wrap"><div className="preview-toolbar"><div><FileImage size={15} /><span title={filename}>{filename}</span><span className="source-tag">{example ? "Exemple MVTec" : "Import local"}</span></div><button className="text-button" onClick={() => uploadRef.current?.click()}>Changer <RefreshCw size={13} /></button></div>
                <InspectionImage key={[collection, category, preview, prediction?.request_id].join("|")}
                  src={preview} alt={`Image industrielle : ${categoryLabels[category]}`} busy={busy}
                  prediction={prediction} annotationUrl={example?.annotation_url} />
              </div>
                : <button className={`dropzone ${draggingFile ? "drag-over" : ""}`} onClick={() => uploadRef.current?.click()} onDragOver={e => { e.preventDefault(); setDraggingFile(true); }} onDragLeave={() => setDraggingFile(false)} onDrop={e => { e.preventDefault(); setDraggingFile(false); chooseFile(e.dataTransfer.files[0]); }}><span className="upload-visual"><ImagePlus size={30} /><span className="upload-mini"><Upload size={12} /></span></span><strong>Importez votre image</strong><span>Glissez une image industrielle ou parcourez vos fichiers.</span><span className="choose-file">Choisir une image <ArrowRight size={15} /></span><small>Votre image n’est pas ajoutée aux données d’entraînement.</small></button>}
              <div className="gallery-section"><div className="gallery-heading"><span>Ou essayez avec un exemple</span><span className="subtle-label">{categoryLabels[category]}</span></div><div className="example-gallery">{examples.slice(0, 8).map(item => <button key={item.id} aria-pressed={example?.id === item.id} className={`example-tile ${example?.id === item.id ? "chosen" : ""}`} title={`${item.defect_type} · ${item.filename}`} onClick={() => { setExample(item); setFile(null); }}><img src={item.url} alt={`${item.defect_type} ${item.filename}`} /><span>{item.label === 0 ? "Normale" : item.defect_type.replaceAll("_", " ")}</span>{example?.id === item.id && <i><Check size={11} /></i>}</button>)}{!examples.length && <span className="subtle-label">Les exemples disponibles s’afficheront ici.</span>}</div><p className="gallery-caption">Exemples du test déjà évalué. Les annotations ne sont pas utilisées pendant l’inférence.</p></div>
            </section>
            <section className="panel decision-panel"><div className="panel-heading"><div><Activity className="panel-icon" size={18} aria-hidden="true" /><h2>Décisions des modèles</h2></div></div>
              <div className="decision-context"><span className="context-icon"><ScanLine size={19} /></span><div>{categoryLabels[category]}<span>{details ? `${details.width} × ${details.height} px · ${profileLabels[details.profile] || details.profile}` : "Chargement du modèle…"}</span></div><span className="profile-badge">{category}</span></div>
              <button className="analyse-button" disabled={!preview || !details || busy || !!error} onClick={analyse}>{busy ? <Loader2 className="spin" size={18} /> : <ScanLine size={18} />}{busy ? "Analyse en cours…" : "Lancer l’inspection"}{!busy && <ArrowUpRight size={18} />}</button>
              {analysisError && <div role="alert" className="inline-error"><AlertTriangle size={16} />{analysisError}</div>}
              {inspectionSummary && <div className={inspectionSummary.alert ? "consensus attention" : "consensus good"}><ShieldCheck size={20} /><div>
                <strong>{inspectionSummary.title}</strong>
                <span>{inspectionSummary.description}</span>
              </div></div>}
              <div className="model-decisions" aria-live="polite">{names.filter(name => details?.models[name]).map(name => {
                const decision = prediction?.models[name];
                return <article className={`model-decision ${decision ? decision.label ? "anomaly" : "normal" : "waiting"}`} key={name}><div className="model-top"><span className="model-icon">{name === "isolation_forest" ? <Layers size={18} /> : <Activity size={18} />}</span><strong>{modelLabels[name]}</strong><span className={`decision-label ${decision ? decision.label ? "bad" : "good" : ""}`}>{busy ? <Loader2 size={12} className="spin" /> : decision ? decision.label ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} /> : <span className="waiting-dot" />}{busy ? "Analyse…" : decision ? decision.label ? "Anomalie signalée" : "Aucune anomalie détectée" : "En attente"}</span></div><div className="score-row"><div><span>SCORE D’ANOMALIE</span><b>{decision ? number(decision.score, 5) : "—"}</b></div><div><span>SEUIL D’ALERTE</span><b className="threshold">{details ? number(details.models[name].threshold, 5) : "—"}</b></div></div>{decision && <div className="decision-explanation">{decision.label ? "Le score dépasse le seuil calibré." : "Le score ne dépasse pas le seuil calibré."}</div>}</article>;
              })}</div>
              {prediction?.references && <>
                <p className="reference-note">Pour comparaison · modèles « {prediction.references_collection} », sans effet sur la décision ni sur les cadres.</p>
                <div className="model-decisions">{names.map(name => {
                  const decision = prediction.references?.[name];
                  return decision && <article className={`model-decision ${decision.label ? "anomaly" : "normal"}`} key={name}>
                    <div className="model-top"><span className="model-icon">{name === "isolation_forest" ? <Layers size={18} /> : <Activity size={18} />}</span><strong>{modelLabels[name]}</strong>
                      <span className={`decision-label ${decision.label ? "bad" : "good"}`}>{decision.label ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />}{decision.label ? "Anomalie signalée" : "Aucune anomalie détectée"}</span></div>
                    <div className="score-row"><div><span>SCORE D’ANOMALIE</span><b>{number(decision.score, 5)}</b></div><div><span>SEUIL D’ALERTE</span><b className="threshold">{number(decision.threshold, 5)}</b></div></div>
                    <div className="decision-explanation">{decision.label ? "Le score dépasse le seuil calibré." : "Le score ne dépasse pas le seuil calibré."}</div>
                  </article>;
                })}</div>
              </>}
              {prediction ? <div className="inspection-done"><span><Clock3 size={14} /> Traitement Python : {number(prediction.latency_ms, 1)} ms</span><button className="text-button" onClick={exportResult}><Download size={14} /> Résultat JSON</button></div> : <p className="waiting-help"><CircleMark /> Le résultat apparaîtra après inspection.</p>}
              <div className="decision-note"><ShieldCheck size={17} /><p>Le score n’est pas une probabilité. Une décision normale ne garantit pas l’absence de défaut.</p></div>
            </section>
          </div><div className="bottom-caption"><span><ShieldCheck size={14} /> Modèles entraînés uniquement sur des images normales.</span><button className="text-button" onClick={() => setHelp(true)}>Comprendre les décisions <ArrowUpRight size={14} /></button></div>
        </>}
        {view === "results" && <ResultsView results={results} collection={collection} refresh={refresh} inspect={c => { changeCategory(c); setView("inspection"); }} />}
        {view === "models" && <ModelsView details={details} category={category} collectionLabel={selectedCollection?.label || ""} mlflowUrl={mlflowUrl} tracking={selectedCollection?.tracking?.parent_run_id} />}
        <footer className="footer"><span>Visual Anomaly Detection <span className="footer-dot">·</span> Industrial Quality Inspection</span><span>Inspection par image · résultats expérimentaux</span></footer>
      </main>
    </div>
    {help && <div className="modal-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) setHelp(false); }}><section role="dialog" aria-modal="true" aria-labelledby="help-title" className="help-modal" onKeyDown={e => { if (e.key === "Tab") { const buttons = e.currentTarget.querySelectorAll<HTMLButtonElement>("button"); if (buttons.length === 1) { e.preventDefault(); buttons[0].focus(); } } }}><button className="icon-button modal-close" autoFocus aria-label="Fermer le guide" onClick={() => setHelp(false)}><X size={20} /></button><div className="eyebrow">LE PIPELINE</div><h2 id="help-title">Du pixel à la décision.</h2><p>Les caractéristiques et seuils de chaque catégorie sont appris sur des images normales.</p>{[{ title: "Prétraiter", text: "L’image est redimensionnée selon la configuration sauvegardée." }, { title: "Décrire", text: "Contours, textures et, selon le profil, statistiques de couleur deviennent un vecteur numérique." }, { title: "Évaluer", text: "Le modèle produit un score d’anomalie pour la pièce." }, { title: "Décider", text: "Une alerte est déclenchée si le score est strictement supérieur au seuil calibré sur des normales réservées." }].map((step, i) => <div className="help-step" key={step.title}><span>{String(i + 1).padStart(2, "0")}</span><div><h3>{step.title}</h3><p>{step.text}</p></div></div>)}<div className="notice">Le test a déjà été consulté : la comparaison de la nouvelle expérience est exploratoire. Une validation indépendante reste nécessaire pour un usage industriel.</div></section></div>}
  </div>;
}

function CircleMark() { return <span className="circle-mark">i</span>; }
function Stat({ icon, value, label }: { icon: React.ReactNode; value?: number; label: string }) { return <div className="stat"><span className="stat-icon">{icon}</span><div><strong>{value == null ? "—" : value.toLocaleString("fr-FR")}</strong><span>{label}</span></div></div>; }

function ResultsView({ results, collection, refresh, inspect }: { results: Results | null; collection: string; refresh: number; inspect: (category: string) => void }) {
  const [selectedModel, setModel] = useState<ModelName>("one_class_svm");
  const [metric, setMetric] = useState<Metric>("auroc");
  const [compare, setCompare] = useState(true);
  const [other, setOther] = useState<Results | null>(null);
  const [comparisonError, setComparisonError] = useState("");
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState<Metric | "category">("category");
  const [descending, setDescending] = useState(false);
  const comparisonCollection = collection === "baseline" ? "refined" : collection === "local" ? "resnet" : "baseline";
  useEffect(() => { if (!compare) return; const controller = new AbortController(); setOther(null); setComparisonError(""); api<Results>(`/api/results/${comparisonCollection}`, { signal: controller.signal }).then(setOther).catch(e => { if (!controller.signal.aborted) setComparisonError(e.message); }); return () => controller.abort(); }, [compare, comparisonCollection, refresh]);
  if (!results) return <div className="empty-panel"><Loader2 className="spin" size={20} /> Chargement des résultats mesurés…</div>;
  const availableModels = names.filter(name => results.summary.models[name]);
  const model = availableModels.includes(selectedModel) ? selectedModel : availableModels[0];
  const comparisonModel = model === "local_similarity" ? "one_class_svm" : model;
  const rows = results.rows.filter(row => row.model === model && row.category.toLowerCase().includes(search.toLowerCase())).sort((a, b) => { const value = sort === "category" ? a.category.localeCompare(b.category) : (a[sort] ?? -1) - (b[sort] ?? -1); return descending ? -value : value; });
  function toggleSort(key: typeof sort) { if (key === sort) setDescending(n => !n); else { setSort(key); setDescending(key !== "category"); } }
  return <div className="results-view"><div className="results-controls"><div className="section-title"><BarChart3 size={20} /><h2>Performances par catégorie</h2></div><select aria-label="Modèle à comparer" value={model} onChange={e => setModel(e.target.value as ModelName)}>{availableModels.map(name => <option key={name} value={name}>{modelLabels[name]}</option>)}</select></div><div className="metric-cards">{metrics.map(key => <button key={key} aria-pressed={metric === key} className={`metric-card ${metric === key ? "active" : ""}`} onClick={() => setMetric(key)}><span>{metricLabels[key]} <ArrowUpRight size={15} /></span><strong>{number(results.summary.models[model][key].macro_mean)}</strong><small>{results.summary.models[model][key].valid_categories} / {results.summary.models[model][key].total_categories} catégories</small></button>)}</div><div className="panel chart-panel"><div className="panel-heading"><h2>{metricLabels[metric]} · {modelLabels[model]}</h2><label className="toggle-label"><input type="checkbox" checked={compare} onChange={e => setCompare(e.target.checked)} /> Comparer les expériences</label></div><div className="chart-legend"><span><i className={collection} />{collectionLabels[collection]}</span>{compare && <span><i className={comparisonCollection} />{collectionLabels[comparisonCollection]}{comparisonModel !== model ? ` · ${modelLabels[comparisonModel]}` : ""}</span>}<small>Échelle 0 → 1</small></div>{comparisonError && compare && <p className="inline-error">Comparaison indisponible : {comparisonError}</p>}<div className="horizontal-chart">{results.summary.categories.map(category => { const row = results.rows.find(r => r.category === category && r.model === model); const alt = other?.rows.find(r => r.category === category && r.model === comparisonModel); return <div className="chart-row" key={category}><button onClick={() => inspect(category)}>{category}</button><div className="bar-stack"><div className={`chart-bar ${collection}`} style={{ width: `${(row?.[metric] ?? 0) * 100}%` }} title={`${category} : ${number(row?.[metric])}`} /><div className={`chart-bar ${comparisonCollection} ${!compare || !other ? "invisible" : ""}`} style={{ width: `${(alt?.[metric] ?? 0) * 100}%` }} /></div><span>{number(row?.[metric])}</span></div>; })}</div><p className="chart-caption">Moyennes non pondérées entre catégories. Les scores bruts des modèles ne sont pas agrégés en une AUROC globale.</p></div><div className="panel results-table"><div className="panel-heading"><h2>Détail des mesures</h2><label className="search-box"><Search size={15} /><input value={search} onChange={e => setSearch(e.target.value)} placeholder="Rechercher une catégorie…" aria-label="Rechercher une catégorie" /></label></div><div className="table-scroll"><table><thead><tr><th><button onClick={() => toggleSort("category")}>Catégorie {sort === "category" ? descending ? "↓" : "↑" : ""}</button></th>{metrics.map(key => <th key={key}><button onClick={() => toggleSort(key)}>{metricLabels[key]} {sort === key ? descending ? "↓" : "↑" : ""}</button></th>)}<th>Images de test</th><th /></tr></thead><tbody>{rows.map(row => <tr key={row.category}><td><strong>{row.category}</strong><span>{categoryLabels[row.category]}</span></td>{metrics.map(key => <td key={key}>{number(row[key])}</td>)}<td>{row.n_test}</td><td><button className="icon-button" aria-label={`Inspecter ${row.category}`} onClick={() => inspect(row.category)}><ArrowUpRight size={16} /></button></td></tr>)}{!rows.length && <tr><td colSpan={7}>Aucune catégorie ne correspond à votre recherche.</td></tr>}</tbody></table></div></div><div className="notice"><AlertTriangle size={18} /><p>Le test officiel a déjà été consulté. Cette comparaison est exploratoire. La nouvelle calibration vise 10 % de fausses alertes nominales, contre 5 % pour la baseline : les seuils participent aussi au compromis précision / rappel.</p></div></div>;
}

function ModelsView({ details, category, collectionLabel, mlflowUrl, tracking }: { details: Details | null; category: string; collectionLabel: string; mlflowUrl: string; tracking?: string }) {
  const [copied, setCopied] = useState(false);
  if (!details) return <div className="empty-panel"><Loader2 className="spin" size={20} /> Chargement des modèles…</div>;
  return <div className="models-view"><div className="model-overview panel"><div className="large-model-icon"><Cpu size={30} /></div><div><span className="eyebrow">{collectionLabel}</span><h2>{categoryLabels[category]} <span>/ {category}</span></h2><p>{details.counts.n_train} normales d’entraînement · {details.counts.n_features?.toLocaleString("fr-FR")} caractéristiques · profil {details.profile}</p></div><span className="verified-badge"><ShieldCheck size={16} /> Configuration sauvegardée</span></div><div className="model-params-grid">{names.filter(name => details.models[name]).map(name => <section className="panel params-card" key={name}><div className="panel-heading"><h2>{modelLabels[name]}</h2>{name === "isolation_forest" ? <Layers size={20} /> : <Activity size={20} />}</div><div className="params-threshold"><span>SEUIL CALIBRÉ</span><strong>{number(details.models[name].threshold, 6)}</strong></div><dl>{Object.entries(details.models[name].parameters).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{String(value)}</dd></div>)}</dl></section>)}</div><div className="panel training-details"><div className="panel-heading"><h2>Un protocole, des sources distinctes</h2><span className="mini-badge">{details.width} × {details.height} px</span></div><div className="training-counts">{[{ key: "n_train", label: "Normales d’entraînement" }, { key: "n_validation", label: "Normales de validation" }, { key: "n_selection", label: "Sources de sélection" }, { key: "n_calibration", label: "Normales de calibration" }].map(item => <div key={item.key}><strong>{details.counts[item.key] == null ? "—" : details.counts[item.key]}</strong><span>{item.label}</span></div>)}</div><details><summary>Caractéristiques et versions logicielles</summary><p className="schema-value">{details.feature_schema}</p><dl className="versions">{Object.entries(details.versions).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl></details></div><div className="mlflow-card"><div><span className="mlflow-symbol"><FlaskConical size={27} /></span><div><h2>Tout retrouver dans MLflow.</h2><p>Paramètres, métriques réelles, essais de sélection et artefacts des modèles.</p></div></div><a className="dark-button" href={mlflowUrl} target="_blank" rel="noreferrer">Ouvrir l’expérience <ExternalLink size={16} /></a>{tracking && <div className="run-id"><span>Exécution principale</span><code>{tracking}</code><button className="text-button" onClick={async () => { try { await navigator.clipboard.writeText(tracking); setCopied(true); window.setTimeout(() => setCopied(false), 1500); } catch { setCopied(false); } }}>{copied ? "Copié" : "Copier"} {copied && <Check size={13} />}</button></div>}</div></div>;
}
