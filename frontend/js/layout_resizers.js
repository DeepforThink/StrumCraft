/**
 * Native-Grade Draggable Split-Pane Resizers (Left Sidebar, Bottom Rosewood Stage, Right AI Drawer).
 */
const LAYOUT_STORAGE_KEY = "strumcraft_layout_v1";

export function initSplitResizers({ $, state, setFretboardVisible, setAiDrawerOpen }) {
  const sidebar = $("studioSidebar");
  const dock = $("performanceDock");
  const aiDrawer = $("aiDrawer");
  const rLeft = $("resizerLeft");
  const rBottom = $("resizerBottom");
  const rRight = $("resizerRight");

  const defaults = { leftW: 244, rightW: 316, dockH: 214 };
  let saved = { ...defaults };
  try {
    const raw = localStorage.getItem(LAYOUT_STORAGE_KEY);
    if (raw) saved = { ...defaults, ...JSON.parse(raw) };
  } catch (_) {}

  const persist = () => {
    try {
      localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(saved));
    } catch (_) {}
  };

  if (sidebar && saved.leftW) sidebar.style.width = `${saved.leftW}px`;
  if (dock && saved.dockH) dock.style.height = `${saved.dockH}px`;
  if (aiDrawer && saved.rightW) aiDrawer.style.width = `${saved.rightW}px`;

  if (rLeft && sidebar) {
    rLeft.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      rLeft.classList.add("is-dragging");
      document.body.classList.add("is-resizing-col");
      const startX = e.clientX;
      const startW = sidebar.getBoundingClientRect().width;

      const onMove = (ev) => {
        const nextW = startW + (ev.clientX - startX);
        if (nextW < 120) {
          state.showSidebar = false;
          $("btnToggleSidebar")?.classList.remove("active");
          $("studioShell")?.classList.add("sidebar-collapsed");
          return;
        }
        const clamped = Math.round(Math.max(190, Math.min(440, nextW)));
        sidebar.style.width = `${clamped}px`;
        saved.leftW = clamped;
      };
      const onUp = () => {
        rLeft.classList.remove("is-dragging");
        document.body.classList.remove("is-resizing-col");
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        persist();
      };
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    });
    rLeft.addEventListener("dblclick", () => {
      saved.leftW = defaults.leftW;
      sidebar.style.width = `${defaults.leftW}px`;
      persist();
    });
  }

  if (rBottom && dock) {
    rBottom.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      rBottom.classList.add("is-dragging");
      document.body.classList.add("is-resizing-row");
      const startY = e.clientY;
      const startH = dock.getBoundingClientRect().height;
      const maxH = Math.min(420, Math.round(window.innerHeight * 0.56));

      const onMove = (ev) => {
        const nextH = startH + (startY - ev.clientY);
        if (nextH < 92) {
          if (state.showFretboard) setFretboardVisible(false);
          return;
        }
        if (!state.showFretboard) setFretboardVisible(true);
        const clamped = Math.round(Math.max(138, Math.min(maxH, nextH)));
        dock.style.height = `${clamped}px`;
        saved.dockH = clamped;
      };
      const onUp = () => {
        rBottom.classList.remove("is-dragging");
        document.body.classList.remove("is-resizing-row");
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        persist();
      };
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    });
    rBottom.addEventListener("dblclick", () => {
      setFretboardVisible(true);
      saved.dockH = defaults.dockH;
      dock.style.height = `${defaults.dockH}px`;
      persist();
    });
  }

  if (rRight && aiDrawer) {
    rRight.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      rRight.classList.add("is-dragging");
      document.body.classList.add("is-resizing-col");
      const startX = e.clientX;
      const startW = aiDrawer.getBoundingClientRect().width;

      const onMove = (ev) => {
        const nextW = startW + (startX - ev.clientX);
        if (nextW < 185) {
          setAiDrawerOpen(false);
          return;
        }
        const clamped = Math.round(Math.max(260, Math.min(520, nextW)));
        aiDrawer.style.width = `${clamped}px`;
        saved.rightW = clamped;
      };
      const onUp = () => {
        rRight.classList.remove("is-dragging");
        document.body.classList.remove("is-resizing-col");
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        persist();
      };
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    });
    rRight.addEventListener("dblclick", () => {
      saved.rightW = defaults.rightW;
      aiDrawer.style.width = `${defaults.rightW}px`;
      persist();
    });
  }
}
