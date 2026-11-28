(function () {
  "use strict";

  if (new URLSearchParams(location.search).get("rehearsal") !== "1") return;
  const $ = (id) => document.getElementById(id);

  window.startHriRehearsal = (onState, prepareBackdrop) => {
    let participant = null;
    let state = { state: "join" };
    let busy = false;
    let pending = null;
    let timer = null;
    let preparedBackdrop = null;

    async function send(action, fields = {}) {
      if (busy || !participant) return;
      busy = true;
      const request = pending || {
        action, participant, period: state.period,
        request_id: crypto.randomUUID(), ...fields,
      };
      try {
        const response = await fetch("/api/studio3d/rehearsal", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(request),
        });
        pending = null;
        if (!response.ok) {
          const failure = await response.json();
          $("rehearsalStatus").textContent = response.status === 404
            ? "The server has not enabled rehearsal." : failure.error;
          return;
        }
        const next = await response.json();
        if (next.backdrop && next.backdrop.id !== preparedBackdrop) {
          $("rehearsalStatus").textContent = "Loading the registered backdrop…";
          try {
            await prepareBackdrop(next.backdrop);
            preparedBackdrop = next.backdrop.id;
          } catch (error) {
            $("rehearsalStatus").textContent = `Backdrop unavailable. ${error.message}`;
            $("rehearsalStart").hidden = true;
            retry.hidden = false;
            return;
          }
        }
        if (request.action === "ratings") $("rehearsalRatings").reset();
        const previous = state;
        state = next;
        render(next, previous);
      } catch (error) {
        pending = request;
        $("rehearsalStatus").textContent =
          "Connection interrupted. Use Retry to check whether the last action was saved.";
        retry.hidden = false;
      } finally {
        busy = false;
      }
    }

    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "btn-secondary";
    retry.textContent = "Retry";
    retry.hidden = true;
    retry.onclick = () => send("status");
    $("rehearsalStatus").after(retry);

    function render(next, previous) {
      retry.hidden = true;
      const active = next.state === "active";
      const ready = next.state === "ready";
      $("rehearsalJoin").hidden = true;
      $("rehearsalStart").hidden = !ready;
      $("rehearsalActions").hidden = !active;
      $("rehearsalRatings").hidden = next.state !== "finished";
      const showTrust = next.state === "finished" && next.trust_required;
      $("rehearsalTrustItem").hidden = !showTrust;
      $("rehearsalTrust").disabled = !showTrust;
      $("rehearsalTrust").required = Boolean(showTrust);
      $("rehearsalCameraHelp").textContent = next.orbit ? "Drag to orbit. Scroll to zoom." : "Fixed view.";
      document.documentElement.classList.toggle("round-active", active);
      document.documentElement.classList.toggle("show-belief", active && next.belief_on);
      const label = `Round ${next.period} of 4`;
      const messages = {
        ready: `${label}. Begin when ready.`,
        active: next.clicked ? `${label}. Grasp outside the target band. You can adjust and try again.` : label,
        finished: `${label}. ${{ success: "Target reached.", timeout: "Time expired.", stopped: "Round ended." }[next.reason]}`,
        complete: "All four rounds and ratings saved.",
      };
      $("rehearsalStatus").textContent = messages[next.state];
      window.clearInterval(timer);
      if (active) {
        const deadline = performance.now() + 1000 * next.remaining_sec;
        const tick = () => {
          const remaining = Math.ceil(Math.max(0, deadline - performance.now()) / 1000);
          $("rehearsalClock").textContent = `${remaining} s remaining`;
          if (remaining === 0 && !pending) send("status");
        };
        timer = window.setInterval(tick, 250);
        tick();
      }
      onState(next, previous);
    }

    document.documentElement.classList.add("rehearsal");
    $("rehearsalPanel").hidden = false;
    $("rehearsalJoin").onsubmit = (event) => {
      event.preventDefault();
      if (busy || pending) return;
      participant = $("rehearsalCode").value.trim();
      send("status");
    };
    $("rehearsalStart").onclick = () => send("start");
    $("rehearsalRealign").onclick = () => send("realign");
    $("rehearsalRepick").onclick = () => send("repick");
    $("rehearsalStop").onclick = () => send("stop");
    $("rehearsalRatings").onsubmit = (event) => {
      event.preventDefault();
      const ratings = Object.fromEntries(
        [...new FormData(event.currentTarget)].map(([key, value]) => [key, Number(value)])
      );
      const { trust, ...tlx } = ratings;
      send("ratings", { ratings: tlx, trust });
    };

    return {
      canOrbit: () => state.state === "active" && state.orbit,
      click: (u, v, camera) => {
        if (state.state === "active" && !pending) send("click", { pixel: [u, v], camera_pos: camera.pos_m });
      },
    };
  };
})();
