/**
 * Elastic Slider — React Bits (Ported to Vanilla JS)
 * Physics-based rubber-band elastic stretching slider with second-order spring dynamics.
 * Reference: https://reactbits.dev/components/elastic-slider
 */

(function (root, factory) {
  if (typeof define === "function" && define.amd) {
    define([], factory);
  } else if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.createElasticSlider = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const TAU = Math.PI * 2;

  const clamp = (val, min, max) => Math.min(max, Math.max(min, val));

  const rubber = (distance, limit) =>
    limit > 0 ? 2 * (1 / (1 + Math.exp(-distance / limit)) - 0.5) * limit : 0;

  const prefersReduced = () =>
    typeof window !== "undefined" &&
    (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false);

  function createElasticSlider(container, options = {}) {
    if (typeof container === "string") {
      container = document.querySelector(container);
    }
    if (!container) return null;

    const input = options.input
      ? typeof options.input === "string"
        ? document.querySelector(options.input)
        : options.input
      : null;

    const startingValue = Number(
      options.startingValue ?? (input ? input.min : 0) ?? 0
    );
    const maxValue = Number(
      options.maxValue ?? (input ? input.max : 100) ?? 100
    );
    const stepSize = Number(
      options.stepSize ?? (input ? input.step : 1) ?? 1
    );
    const isStepped = options.isStepped !== false && stepSize > 0;
    const initialValue = Number(
      options.value ??
        options.defaultValue ??
        (input ? input.value : startingValue) ??
        startingValue
    );

    let lo = Math.min(startingValue, maxValue);
    let hi = Math.max(startingValue, maxValue);
    let span = hi - lo || 1;
    const step = isStepped && stepSize > 0 ? stepSize : 0;

    const settings = {
      lo,
      hi,
      span,
      step,
      origin: 0,
      thickness: Math.max(1, Number(options.thickness ?? 7)),
      activeThickness: Math.max(1, Number(options.activeThickness ?? 13)),
      radius: options.radius !== undefined ? Number(options.radius) : undefined,
      growOnHover: options.growOnHover !== false,
      maxStretch: Math.max(0, Number(options.maxStretch ?? 45)),
      bounce: clamp(Number(options.bounce ?? 0.55), 0, 0.95),
      jumpToClick: options.jumpToClick !== false,
      thumb: options.thumb !== false,
      bubble: options.bubble !== false,
      ticks: options.ticks === true,
      formatValue:
        typeof options.formatValue === "function" ? options.formatValue : null,
      onChange: options.onChange || null,
      onChangeEnd: options.onChangeEnd || null,
      ariaLabel: options.ariaLabel || (input ? input.getAttribute("aria-label") : "") || "Slider"
    };

    let current = clamp(initialValue, lo, hi);

    const snap = raw => {
      let next = clamp(raw, settings.lo, settings.hi);
      if (settings.step) {
        next =
          clamp(
            settings.lo + Math.round((next - settings.lo) / settings.step) * settings.step,
            settings.lo,
            settings.hi
          );
      }
      return Number(next.toFixed(10));
    };

    // Motion state
    const motion = {
      p: (current - lo) / span,
      vp: 0,
      target: (current - lo) / span,
      s: 0,
      vs: 0,
      side: 1,
      held: false,
      a: 0,
      va: 0,
      goal: 0,
      length: 0,
      dragging: false,
      hovered: false,
      focused: false,
      raf: 0,
      last: 0,
      ready: false
    };

    let drag = null;

    // DOM Elements construction
    const rootEl = document.createElement("div");
    rootEl.className = "elastic-slider";
    if (options.trackColor) rootEl.style.setProperty("--elastic-slider-track", options.trackColor);
    if (options.rangeColor) rootEl.style.setProperty("--elastic-slider-range", options.rangeColor);
    if (options.iconColor) rootEl.style.setProperty("--elastic-slider-icon", options.iconColor);
    if (options.thumbColor) rootEl.style.setProperty("--elastic-slider-thumb", options.thumbColor);

    const bodyEl = document.createElement("div");
    bodyEl.className = "elastic-slider__body";
    rootEl.appendChild(bodyEl);

    let startIconEl = null;
    if (options.leftIcon) {
      startIconEl = document.createElement("span");
      startIconEl.className = "elastic-slider__icon start-icon";
      startIconEl.setAttribute("aria-hidden", "true");
      const inner = document.createElement("span");
      inner.className = "elastic-slider__icon-inner";
      if (typeof options.leftIcon === "string") {
        inner.innerHTML = options.leftIcon;
      } else if (options.leftIcon instanceof Node) {
        inner.appendChild(options.leftIcon);
      }
      startIconEl.appendChild(inner);
      bodyEl.appendChild(startIconEl);
    }

    const hitEl = document.createElement("div");
    hitEl.className = "elastic-slider__hit";
    hitEl.setAttribute("role", "slider");
    hitEl.setAttribute("tabindex", "0");
    hitEl.setAttribute("aria-label", settings.ariaLabel);
    hitEl.setAttribute("aria-valuemin", String(lo));
    hitEl.setAttribute("aria-valuemax", String(hi));
    hitEl.setAttribute("aria-valuenow", String(current));
    bodyEl.appendChild(hitEl);

    const trackEl = document.createElement("div");
    trackEl.className = "elastic-slider__track";
    hitEl.appendChild(trackEl);

    const rangeEl = document.createElement("div");
    rangeEl.className = "elastic-slider__range";
    trackEl.appendChild(rangeEl);

    // Ticks
    const renderTicks = () => {
      trackEl.querySelectorAll(".elastic-slider__tick").forEach(el => el.remove());
      rangeEl.querySelectorAll(".elastic-slider__tick").forEach(el => el.remove());
      if (!settings.ticks || settings.step <= 0) return;
      const rawCount = Math.round((settings.hi - settings.lo) / settings.step);
      if (rawCount <= 0) return;
      const count = rawCount <= 20 ? rawCount : 20;
      for (let i = 1; i < count; i++) {
        const frac = i / count;
        const tick = document.createElement("span");
        tick.className = "elastic-slider__tick";
        tick.style.left = `${(frac * 100).toFixed(2)}%`;
        trackEl.appendChild(tick);

        const fillTick = document.createElement("span");
        fillTick.className = "elastic-slider__tick elastic-slider__tick--fill";
        fillTick.style.left = `${(frac * 100).toFixed(2)}%`;
        rangeEl.appendChild(fillTick);
      }
    };
    renderTicks();

    let thumbEl = null;
    if (settings.thumb) {
      thumbEl = document.createElement("span");
      thumbEl.className = "elastic-slider__thumb";
      thumbEl.setAttribute("aria-hidden", "true");
      hitEl.appendChild(thumbEl);
    }

    let bubbleEl = null;
    let bubbleTextEl = null;
    if (settings.bubble) {
      bubbleEl = document.createElement("span");
      bubbleEl.className = "elastic-slider__bubble";
      bubbleEl.setAttribute("aria-hidden", "true");
      bubbleTextEl = document.createElement("span");
      bubbleTextEl.className = "elastic-slider__bubble-text";
      bubbleEl.appendChild(bubbleTextEl);
      hitEl.appendChild(bubbleEl);
    }

    let endIconEl = null;
    if (options.rightIcon) {
      endIconEl = document.createElement("span");
      endIconEl.className = "elastic-slider__icon end-icon";
      endIconEl.setAttribute("aria-hidden", "true");
      const inner = document.createElement("span");
      inner.className = "elastic-slider__icon-inner";
      if (typeof options.rightIcon === "string") {
        inner.innerHTML = options.rightIcon;
      } else if (options.rightIcon instanceof Node) {
        inner.appendChild(options.rightIcon);
      }
      endIconEl.appendChild(inner);
      bodyEl.appendChild(endIconEl);
    }

    container.appendChild(rootEl);

    const getLabel = val => {
      if (settings.formatValue) return settings.formatValue(val);
      return String(val);
    };

    const updateLabel = val => {
      const text = getLabel(val);
      hitEl.setAttribute("aria-valuenow", String(val));
      hitEl.setAttribute("aria-valuetext", text);
      if (bubbleTextEl) bubbleTextEl.textContent = text;
    };
    updateLabel(current);

    const pulse = side => {
      const icon = (side > 0 ? endIconEl : startIconEl)?.firstElementChild;
      if (!icon || prefersReduced()) return;
      if (typeof icon.animate === "function") {
        icon.animate(
          [
            { transform: "scale(1)" },
            { transform: "scale(1.35)" },
            { transform: "scale(1)" }
          ],
          { duration: 280, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" }
        );
      }
    };

    const bump = side => {
      if (!settings.maxStretch || motion.held || Math.abs(motion.vs) > 40 || Math.abs(motion.s) > 2)
        return;
      motion.side = side;
      motion.vs = settings.maxStretch * 5.5;
      pulse(side);
      kick();
    };

    const paint = () => {
      const m = motion;
      const s = settings;
      if (!trackEl || !rangeEl) return;

      const thick = s.thickness + (s.activeThickness - s.thickness) * m.a;
      trackEl.style.height = `${thick.toFixed(2)}px`;

      const length = Math.max(1, m.length);
      const along = 1 + m.s / length;
      const across = 1 - 0.22 * clamp(m.s / Math.max(1, s.maxStretch), -1, 1);
      const atEnd = m.side > 0;
      trackEl.style.transformOrigin = atEnd ? "0% 50%" : "100% 50%";

      const scaleX = along;
      const scaleY = across;
      trackEl.style.transform = `scale(${scaleX.toFixed(4)}, ${scaleY.toFixed(4)})`;

      const p = clamp(m.p, 0, 1);
      const from = (Math.min(s.origin, p) * 100).toFixed(3);
      const to = ((1 - Math.max(s.origin, p)) * 100).toFixed(3);
      const round = (s.radius ?? thick / 2).toFixed(2);
      rangeEl.style.clipPath = `inset(0 ${to}% 0 ${from}% round ${round}px)`;

      const position = atEnd ? p * length * along : length - (1 - p) * length * along;
      const shift = `translate3d(${position.toFixed(2)}px, 0, 0)`;

      if (thumbEl) {
        thumbEl.style.transform = `${shift} scale(${(1 + 0.12 * m.a).toFixed(3)})`;
      }

      if (bubbleEl) {
        bubbleEl.style.transform = `${shift} translate(-50%, 0) scale(${(0.7 + 0.3 * m.a).toFixed(3)})`;
        bubbleEl.style.opacity = clamp(m.a * 1.4 - 0.2, 0, 1).toFixed(3);
      }

      const startShift = atEnd ? 0 : m.s;
      const endShift = atEnd ? m.s : 0;
      const iconScale = (1 + 0.08 * m.a).toFixed(3);

      if (startIconEl) {
        startIconEl.style.transform = `translate3d(${(-startShift).toFixed(2)}px, 0, 0) scale(${iconScale})`;
      }
      if (endIconEl) {
        endIconEl.style.transform = `translate3d(${endShift.toFixed(2)}px, 0, 0) scale(${iconScale})`;
      }
    };

    const frame = now => {
      const m = motion;
      m.raf = 0;
      const s = settings;
      const elapsed = clamp((now - m.last) / 1000, 0, 1 / 20);
      m.last = now;

      if (prefersReduced()) {
        m.p = m.target;
        m.vp = 0;
        if (!m.held) {
          m.s = 0;
          m.vs = 0;
        }
        m.a = m.goal;
        m.va = 0;
      } else {
        const steps = Math.max(1, Math.ceil(elapsed / (1 / 240)));
        const dt = elapsed / steps;
        const fillOmega = TAU / (m.dragging ? 0.09 : 0.3);
        const fillZeta = m.dragging ? 1 : 0.86;
        const stretchOmega = TAU / 0.42;
        const stretchZeta = 1 - 0.9 * s.bounce;
        const activeOmega = TAU / 0.32;

        for (let i = 0; i < steps; i++) {
          m.vp += (-fillOmega * fillOmega * (m.p - m.target) - 2 * fillZeta * fillOmega * m.vp) * dt;
          m.p += m.vp * dt;
          if (!m.held) {
            m.vs += (-stretchOmega * stretchOmega * m.s - 2 * stretchZeta * stretchOmega * m.vs) * dt;
            m.s += m.vs * dt;
          }
          m.va += (-activeOmega * activeOmega * (m.a - m.goal) - 2 * 0.9 * activeOmega * m.va) * dt;
          m.a += m.va * dt;
        }
      }

      const settled =
        Math.abs(m.p - m.target) < 0.0004 &&
        Math.abs(m.vp) < 0.002 &&
        (m.held || (Math.abs(m.s) < 0.05 && Math.abs(m.vs) < 0.5)) &&
        Math.abs(m.a - m.goal) < 0.002 &&
        Math.abs(m.va) < 0.005;

      if (settled) {
        m.p = m.target;
        m.vp = 0;
        m.a = m.goal;
        m.va = 0;
        if (!m.held) {
          m.s = 0;
          m.vs = 0;
        }
      }

      paint();
      if (!settled || m.dragging) {
        m.raf = requestAnimationFrame(frame);
      }
    };

    const kick = () => {
      if (motion.raf || typeof window === "undefined") return;
      motion.last = performance.now();
      motion.raf = requestAnimationFrame(frame);
    };

    const refreshGoal = () => {
      motion.goal =
        (motion.hovered && settings.growOnHover) || motion.dragging || motion.focused ? 1 : 0;
      kick();
    };

    const commit = (next, triggerChange = true, targetFraction = null) => {
      const s = settings;
      motion.target = targetFraction !== null ? clamp(targetFraction, 0, 1) : (next - s.lo) / s.span;
      kick();
      if (next === current) return;
      current = next;
      updateLabel(next);

      if (input && triggerChange) {
        input.value = String(next);
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      }
      if (triggerChange && typeof s.onChange === "function") {
        s.onChange(next);
      }
    };

    const along = event => {
      const rect = hitEl.getBoundingClientRect();
      if (!rect) return 0;
      return event.clientX - rect.left;
    };

    const follow = event => {
      if (!drag) return;
      const m = motion;
      const s = settings;
      const length = Math.max(1, m.length);
      const position = along(event);
      const fraction =
        drag.from === null ? position / length : drag.from + (position - drag.origin) / length;
      const over =
        fraction < 0 ? -fraction * length : fraction > 1 ? (fraction - 1) * length : 0;

      if (over > 0 && s.maxStretch > 0) {
        const side = fraction < 0 ? -1 : 1;
        if (!m.held || m.side !== side) pulse(side);
        m.held = true;
        m.side = side;
        m.s = rubber(over, s.maxStretch);
        m.vs = 0;
      } else if (m.held) {
        m.held = false;
      }

      commit(snap(s.lo + clamp(fraction, 0, 1) * s.span), true, fraction);
    };

    const onPointerMove = event => {
      if (!drag || drag.id !== event.pointerId) return;
      follow(event);
    };

    const onPointerUp = event => {
      if (!drag || (event && event.pointerId !== undefined && drag.id !== event.pointerId)) return;
      release();
    };

    const release = () => {
      if (!drag) return;
      drag = null;
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
      motion.dragging = false;
      motion.held = false;
      motion.target = (current - settings.lo) / settings.span;
      kick();
      hitEl.removeAttribute("data-dragging");
      refreshGoal();
      if (typeof settings.onChangeEnd === "function") {
        settings.onChangeEnd(current);
      }
    };

    const onPointerDown = event => {
      if (event.button !== 0) return;
      event.preventDefault();
      if (!motion.length) {
        motion.length = hitEl.clientWidth || hitEl.getBoundingClientRect().width || 1;
      }
      try {
        hitEl.setPointerCapture(event.pointerId);
      } catch (_) {}
      drag = {
        id: event.pointerId,
        origin: along(event),
        from: settings.jumpToClick ? null : motion.target
      };
      motion.dragging = true;
      hitEl.setAttribute("data-dragging", "");
      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", onPointerUp);
      window.addEventListener("pointercancel", onPointerUp);
      refreshGoal();
      if (settings.jumpToClick) {
        const frac = clamp(along(event) / Math.max(1, motion.length), 0, 1);
        commit(snap(settings.lo + frac * settings.span), true, frac);
      }
    };

    const onKeyDown = event => {
      const s = settings;
      const unit = s.step || s.span / 100;
      const large = Math.max(unit, s.span / 10);
      const now = current;
      const keys = {
        ArrowRight: now + unit,
        ArrowUp: now + unit,
        ArrowLeft: now - unit,
        ArrowDown: now - unit,
        PageUp: now + large,
        PageDown: now - large,
        Home: s.lo,
        End: s.hi
      };
      if (!(event.key in keys)) return;
      event.preventDefault();
      const wanted = keys[event.key];
      const next = snap(wanted);
      if (next === now) {
        if (wanted !== now) bump(wanted > now ? 1 : -1);
        return;
      }
      commit(next);
      if (typeof s.onChangeEnd === "function") {
        s.onChangeEnd(next);
      }
    };

    rootEl.addEventListener("pointerenter", () => {
      motion.hovered = true;
      refreshGoal();
    });

    rootEl.addEventListener("pointerleave", () => {
      motion.hovered = false;
      refreshGoal();
    });

    hitEl.addEventListener("pointerdown", onPointerDown);
    hitEl.addEventListener("keydown", onKeyDown);

    hitEl.addEventListener("focus", event => {
      motion.focused = event.currentTarget.matches(":focus-visible");
      refreshGoal();
    });

    hitEl.addEventListener("blur", () => {
      motion.focused = false;
      refreshGoal();
    });

    const measure = () => {
      motion.length = hitEl.clientWidth;
      paint();
    };

    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(measure);
      ro.observe(hitEl);
    }
    measure();

    // Sync from native input if value or bounds modified externally
    if (input) {
      const onExternalChange = () => {
        const val = Number(input.value);
        if (!isNaN(val) && val !== current) {
          commit(snap(val), false);
        }
      };
      const onBoundsChange = () => {
        const nextLo = Number(input.min);
        const nextHi = Number(input.max);
        if (!isNaN(nextLo) && !isNaN(nextHi) && nextHi >= nextLo) {
          settings.lo = nextLo;
          settings.hi = nextHi;
          settings.span = nextHi - nextLo || 1;
          hitEl.setAttribute("aria-valuemin", String(nextLo));
          hitEl.setAttribute("aria-valuemax", String(nextHi));
          const val = Number(input.value);
          const next = snap(isNaN(val) ? current : val);
          current = next;
          updateLabel(next);
          renderTicks();
          motion.target = (next - settings.lo) / settings.span;
          kick();
        }
      };
      input.addEventListener("input", onExternalChange);
      input.addEventListener("change", onExternalChange);
      input.addEventListener("boundschange", onBoundsChange);
    }

    // Initial paint
    motion.p = (current - lo) / span;
    motion.target = motion.p;
    paint();

    return {
      getValue: () => current,
      setValue: (val, trigger = true) => commit(snap(val), trigger),
      destroy: () => {
        cancelAnimationFrame(motion.raf);
        rootEl.remove();
      }
    };
  }

  // Auto-init on DOMContentLoaded for elements with data-elastic-slider
  if (typeof document !== "undefined") {
    function autoInit() {
      const gamesEl = document.getElementById("gamesElasticSlider");
      const gamesInput = document.getElementById("games");
      if (gamesEl && gamesInput && !gamesEl.dataset.initialized) {
        gamesEl.dataset.initialized = "true";
        createElasticSlider(gamesEl, {
          input: gamesInput,
          trackColor: "#e5e0d8",
          rangeColor: "#d97706",
          iconColor: "#b45309",
          leftIcon: '<i class="bi bi-lightning-charge-fill"></i>',
          rightIcon: '<i class="bi bi-stack"></i>',
          thickness: 7,
          activeThickness: 13,
          maxStretch: 45,
          bounce: 0.55,
          ticks: true,
          thumb: true,
          bubble: true,
          formatValue: v => `${Math.round(v)} GAMES`
        });
      }

      const nodesEl = document.getElementById("nodesElasticSlider");
      const nodesInput = document.getElementById("nodes");
      if (nodesEl && nodesInput && !nodesEl.dataset.initialized) {
        nodesEl.dataset.initialized = "true";
        createElasticSlider(nodesEl, {
          input: nodesInput,
          trackColor: "#e5e0d8",
          rangeColor: "#0284c7",
          iconColor: "#0369a1",
          leftIcon: '<i class="bi bi-speedometer2"></i>',
          rightIcon: '<i class="bi bi-cpu-fill"></i>',
          thickness: 7,
          activeThickness: 13,
          maxStretch: 45,
          bounce: 0.55,
          ticks: true,
          thumb: true,
          bubble: true,
          formatValue: v => {
            const n = Math.round(v);
            const label = n >= 1000000 ? `${(n / 1000000).toFixed(1).replace(/\.0$/, "")}M` : `${Math.round(n / 1000)}K`;
            let tag = "";
            if (n <= 100000) tag = " (QUICK)";
            else if (n >= 750000) tag = " (DEEP)";
            else tag = " (BALANCED)";
            return `${label} NODES${tag}`;
          }
        });
      }

      const threadsEl = document.getElementById("threadsElasticSlider");
      const threadsInput = document.getElementById("threads");
      if (threadsEl && threadsInput && !threadsEl.dataset.initialized) {
        threadsEl.dataset.initialized = "true";
        createElasticSlider(threadsEl, {
          input: threadsInput,
          trackColor: "#e5e0d8",
          rangeColor: "#24477f",
          iconColor: "#1c3a6b",
          leftIcon: '<i class="bi bi-cpu"></i>',
          rightIcon: '<i class="bi bi-diagram-3-fill"></i>',
          thickness: 7,
          activeThickness: 13,
          maxStretch: 45,
          bounce: 0.55,
          ticks: true,
          thumb: true,
          bubble: true,
          formatValue: v => {
            const t = Math.round(v);
            return `${t} ${t === 1 ? "THREAD" : "THREADS"}`;
          }
        });
      }
    }

    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", autoInit);
    } else {
      autoInit();
    }
  }

  return createElasticSlider;
});
