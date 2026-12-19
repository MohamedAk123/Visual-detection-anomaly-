import { useEffect, useMemo, useRef, useState } from "react";
import { FileImage, RotateCcw, ScanSearch, ZoomIn, ZoomOut } from "lucide-react";
import { api, Annotation, Prediction, Region } from "@/lib/types";

type Props = {
  src: string;
  alt: string;
  busy: boolean;
  prediction: Prediction | null;
  annotationUrl?: string | null;
};

const origin = { x: 0, y: 0 };

function ReferenceContour({ annotation, zoom }: { annotation: Annotation; zoom: number }) {
  const { width, height, contours } = annotation;
  const path = useMemo(() => contours.map(points =>
    "M" + points.map(([x, y]) => (x + 0.5) + " " + (y + 0.5)).join("L") + "Z"
  ).join(""), [contours]);
  return <svg className="region-overlay" viewBox={"0 0 " + width + " " + height} preserveAspectRatio="none"
    role="img" aria-label="Contour de référence annoté par MVTec">
    <path d={path} fill="#00efed" fillOpacity=".14" fillRule="evenodd" stroke="#062935"
      strokeWidth={3.4 / zoom} vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
    <path d={path} fill="none" stroke="#00ffed" strokeWidth={1.8 / zoom}
      vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
  </svg>;
}

export default function InspectionImage({ src, alt, busy, prediction, annotationUrl }: Props) {
  const [ratio, setRatio] = useState(1);
  const [failed, setFailed] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState(origin);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showReference, setShowReference] = useState(false);
  const [reference, setReference] = useState<Annotation | null>(null);
  const [referenceError, setReferenceError] = useState("");
  const photo = useRef<HTMLDivElement>(null);
  const viewport = useRef<HTMLDivElement>(null);
  const panStart = useRef<typeof origin | null>(null);
  const boxes = prediction?.localization?.boxes ?? [];
  const flagged = prediction && Object.values(prediction.models).some(model => model.label === 1);
  const estimate = boxes.length === 1 ? "Zone suspecte estimée par ResNet18." : boxes.length + " zones suspectes estimées par ResNet18.";

  // Gallery annotations are requested only for a manual comparison after inference.
  useEffect(() => {
    if (!showReference || !annotationUrl || reference) return;
    const controller = new AbortController();
    api<Annotation>(annotationUrl, { signal: controller.signal })
      .then(setReference)
      .catch(() => { if (!controller.signal.aborted) setReferenceError("Contour MVTec indisponible."); });
    return () => controller.abort();
  }, [showReference, annotationUrl, reference]);

  useEffect(() => {
    if (prediction && (boxes.length || annotationUrl)) {
      viewport.current?.scrollIntoView({ block: "nearest" });
    }
  }, [prediction, boxes.length, annotationUrl]);

  function changeZoom(scale: number) {
    setPan(scale === 1 ? origin : { x: pan.x * scale / zoom, y: pan.y * scale / zoom });
    setZoom(scale);
  }

  function focusRegion(box: Region) {
    if (!photo.current) return;
    const scale = Math.min(4, Math.max(1, 0.8 / Math.max(box.width, box.height)));
    setShowBoxes(true);
    setZoom(scale);
    setPan(scale === 1 ? origin : {
      x: (0.5 - box.x - box.width / 2) * photo.current.clientWidth * scale,
      y: (0.5 - box.y - box.height / 2) * photo.current.clientHeight * scale,
    });
  }

  return <div ref={viewport} className="image-inspection">
    <div className={"inspection-canvas" + (busy ? " scanning" : "")}
      style={{ cursor: zoom > 1 ? "grab" : "default", touchAction: zoom > 1 ? "none" : "pan-y" }}
      onPointerDown={e => {
        if (zoom > 1) {
          panStart.current = { x: e.clientX, y: e.clientY };
          e.currentTarget.setPointerCapture(e.pointerId);
        }
      }}
      onPointerMove={e => {
        if (!panStart.current) return;
        const dx = e.clientX - panStart.current.x, dy = e.clientY - panStart.current.y;
        setPan(p => ({ x: p.x + dx, y: p.y + dy }));
        panStart.current = { x: e.clientX, y: e.clientY };
      }}
      onLostPointerCapture={() => { panStart.current = null; }}>
      {failed ? <div className="preview-fallback"><FileImage size={30} /><p>Aperçu indisponible.<br />Vous pouvez néanmoins lancer l’analyse.</p></div> :
        <div className="inspection-fit">
          <div ref={photo} className="inspection-photo" style={{
            width: "min(100cqw, " + (100 * ratio) + "cqh)",
            transform: "translate(" + pan.x + "px," + pan.y + "px) scale(" + zoom + ")",
          }}>
            <img src={src} alt={alt} draggable={false} onError={() => setFailed(true)}
              onLoad={e => setRatio(e.currentTarget.naturalWidth / e.currentTarget.naturalHeight)} />
            {showBoxes && boxes.length > 0 && <svg className="region-overlay" role="img"
              aria-label={boxes.length === 1 ? "Une zone suspecte encadrée en rouge" : boxes.length + " zones suspectes encadrées en rouge"}>
              {boxes.map((box, index) => <g key={index} fill="none">
                <rect x={box.x * 100 + "%"} y={box.y * 100 + "%"} width={box.width * 100 + "%"} height={box.height * 100 + "%"}
                  stroke="white" strokeWidth={4.5 / zoom} strokeOpacity=".95" />
                <rect x={box.x * 100 + "%"} y={box.y * 100 + "%"} width={box.width * 100 + "%"} height={box.height * 100 + "%"}
                  stroke="#f20b32" strokeWidth={2.5 / zoom} />
              </g>)}
            </svg>}
            {showReference && reference && <ReferenceContour annotation={reference} zoom={zoom} />}
          </div>
        </div>}
      <i className="frame-corner tl" /><i className="frame-corner tr" /><i className="frame-corner bl" /><i className="frame-corner br" />
      {busy && <div className="scan-line" />}
    </div>
    {prediction && !failed && (boxes.length > 0 || annotationUrl) &&
      <div className="region-tools" role="group" aria-label="Localisation du défaut">
        {boxes.length > 0 && <button aria-pressed={showBoxes} onClick={() => setShowBoxes(!showBoxes)}>
          <i className="box-key" />{boxes.length === 1 ? "Cadre estimé" : "Cadres estimés"}
        </button>}
        {annotationUrl && <button aria-pressed={showReference} onClick={() => {
          setReferenceError(""); setShowReference(!showReference);
        }}><i className="contour-key" />Contour MVTec</button>}
        {boxes.length > 0 && <div className="region-focus">
          {boxes.map((box, i) => <button key={i} onClick={() => focusRegion(box)} aria-label={"Zoom sur la zone " + (i + 1)}>
            <ScanSearch size={15} />{boxes.length === 1 ? "Voir de près" : "Zone " + (i + 1)}
          </button>)}
        </div>}
      </div>}
    <div className="preview-bottom">
      <div className="region-description" role="status">
        {failed ? "Aperçu indisponible" : busy ? "Inspection en cours…" :
          flagged && !boxes.length ? "Alerte sans localisation fiable." :
          boxes.length && showBoxes ? (prediction?.localization?.above_threshold
            ? estimate : "Estimation de ResNet18 sous son seuil d’alerte.") :
          prediction && !flagged ? "Aucune zone signalée par le modèle." : showReference ? null : "Image originale"}
        {!failed && showReference && <span>{referenceError || (reference ? "Le contour turquoise provient de l’annotation MVTec." : "Chargement du contour…")}</span>}
      </div>
      <div className="zoom-controls">
        <button className="icon-button" aria-label="Réduire le zoom" onClick={() => changeZoom(Math.max(1, zoom - .25))} disabled={zoom <= 1}><ZoomOut size={15} /></button>
        <span>{Math.round(zoom * 100)} %</span>
        <button className="icon-button" aria-label="Agrandir l’image" onClick={() => changeZoom(Math.min(4, zoom + .25))} disabled={zoom >= 4}><ZoomIn size={15} /></button>
        <button className="icon-button" aria-label="Réinitialiser le zoom" onClick={() => changeZoom(1)}><RotateCcw size={14} /></button>
      </div>
    </div>
  </div>;
}
