// Frontend logic: theme toggle, form submit, rendering the result.
(function () {

  var slider = document.getElementById("games");
  var sliderValue = document.getElementById("gamesValue");
  var gamesMaxHint = document.getElementById("gamesMaxHint");
  var gamesHintInfo = document.getElementById("gamesHintInfo");
  var usernameInput = document.getElementById("username");

  var playerGamesInfo = {
    username: null,
    timeControl: null,
    eligible: null
  };

  function syncSlider() {
    sliderValue.textContent = slider.value + " GAMES";
  }
  slider.addEventListener("input", syncSlider);
  slider.addEventListener("change", syncSlider);
  syncSlider();

  var nodesSlider = document.getElementById("nodes");
  var nodesValue = document.getElementById("nodesValue");
  function formatNodes(n) {
    return n >= 1000000
      ? (n / 1000000).toFixed(1).replace(/\.0$/, "") + "M"
      : Math.round(n / 1000) + "K";
  }
  function syncNodes() {
    if (!nodesSlider || !nodesValue) return;
    var n = parseInt(nodesSlider.value, 10);
    var label = formatNodes(n) + " NODES";
    if (n <= 100000) label += " (QUICK)";
    else if (n >= 750000) label += " (DEEP)";
    else label += " (BALANCED)";
    nodesValue.textContent = label;
  }
  if (nodesSlider) {
    nodesSlider.addEventListener("input", syncNodes);
    nodesSlider.addEventListener("change", syncNodes);
    syncNodes();
  }

  var threadsSlider = document.getElementById("threads");
  var threadsValue = document.getElementById("threadsValue");
  function syncThreads() {
    if (!threadsSlider || !threadsValue) return;
    var t = parseInt(threadsSlider.value, 10);
    threadsValue.textContent = t + (t === 1 ? " THREAD" : " THREADS");
  }
  if (threadsSlider) {
    threadsSlider.addEventListener("input", syncThreads);
    threadsSlider.addEventListener("change", syncThreads);
    syncThreads();
  }

  var tcRadios = document.querySelectorAll('#timeControlGroup input[name="time_control"]');
  function getSelectedTimeControl() {
    var checked = document.querySelector('#timeControlGroup input[name="time_control"]:checked');
    return checked ? checked.value : "all";
  }
  tcRadios.forEach(function (radio) {
    radio.addEventListener("change", function () {
      schedulePlayerGamesLookup(0);
    });
  });

  var lookupTimer = null;
  function fetchPlayerGamesInfo() {
    if (!usernameInput) return;
    var cleanUser = usernameInput.value.trim().replace(/^@+/, "").toLowerCase();
    var tcVal = getSelectedTimeControl();
    if (!cleanUser) {
      playerGamesInfo = { username: null, timeControl: null, eligible: null };
      slider.max = "200";
      slider.dispatchEvent(new Event("boundschange"));
      if (gamesMaxHint) gamesMaxHint.textContent = "200 (THOROUGH)";
      if (gamesHintInfo) {
        gamesHintInfo.innerHTML = 'Optimal: <strong>30–50 games</strong> of <strong>20–60 moves</strong> (18–144 ply).';
      }
      return;
    }

    fetch("/api/player-games?username=" + encodeURIComponent(cleanUser) + "&time_control=" + encodeURIComponent(tcVal))
      .then(function (res) { return res.json().then(function (d) { return { ok: res.ok, data: d }; }); })
      .then(function (r) {
        if (usernameInput.value.trim().replace(/^@+/, "").toLowerCase() !== cleanUser) return;
        if (!r.ok || !r.data) {
          playerGamesInfo = { username: cleanUser, timeControl: tcVal, eligible: null };
          if (gamesHintInfo && r.data && r.data.error) {
            gamesHintInfo.textContent = r.data.error + " Optimal: 30–50 games of 20–60 moves (18–144 ply).";
          }
          return;
        }
        var eligible = r.data.eligible_games || 0;
        var total = r.data.total_games || 0;
        playerGamesInfo = { username: cleanUser, timeControl: tcVal, eligible: eligible };

        var nextMax = Math.max(200, Math.min(5000, eligible));
        slider.max = String(nextMax);
        slider.dispatchEvent(new Event("boundschange"));
        if (gamesMaxHint) {
          gamesMaxHint.textContent = nextMax > 200 ? nextMax + " (ELIGIBLE)" : "200 (THOROUGH)";
        }
        if (gamesHintInfo) {
          gamesHintInfo.innerHTML =
            "<strong>@" + cleanUser + "</strong> has <strong>" + eligible + "</strong> eligible games (" + total + " total). " +
            "Optimal: <strong>30–50 games</strong> of <strong>" + (r.data.optimal_moves || "20–60 moves (18–144 ply)") + "</strong>.";
        }
      })
      .catch(function () {});
  }

  function schedulePlayerGamesLookup(delayMs) {
    if (lookupTimer) clearTimeout(lookupTimer);
    lookupTimer = setTimeout(fetchPlayerGamesInfo, delayMs);
  }

  if (usernameInput) {
    usernameInput.addEventListener("input", function () { schedulePlayerGamesLookup(500); });
    usernameInput.addEventListener("blur", function () { schedulePlayerGamesLookup(0); });
  }

  var reanalyzeToggle = document.getElementById("reanalyzeToggle");
  var reanalyzeLabel = document.getElementById("reanalyzeLabel");
  if (reanalyzeToggle && reanalyzeLabel) {
    reanalyzeToggle.addEventListener("change", function () {
      reanalyzeLabel.textContent = reanalyzeToggle.checked ? "FORCE RE-ANALYZE" : "USE CHECKPOINT";
    });
  }

  var form = document.getElementById("analyzeForm");
  var errorBox = document.getElementById("error");
  var loading = document.getElementById("loading");
  var result = document.getElementById("result");
  var button = document.getElementById("submitBtn");

  // green for low (<35), yellow for moderate (35-50), red for high (>=50, 1% FPR threshold)
  function colorFor(score) {
    if (score < 35) return "var(--good)";
    if (score < 50) return "var(--accent-yellow)";
    return "var(--bad)";
  }

  var chartInstances = { trend: null, accuracy: null, dist: null };

  function destroyCharts() {
    Object.keys(chartInstances).forEach(function (k) {
      if (chartInstances[k]) {
        chartInstances[k].destroy();
        chartInstances[k] = null;
      }
    });
  }

  function renderStatisticalCharts(data) {
    var section = document.getElementById("statsChartsSection");
    if (!section) return;
    if (typeof window.Chart !== "function" || !Array.isArray(data.games) || data.games.length === 0) {
      section.hidden = true;
      return;
    }

    destroyCharts();
    section.hidden = false;

    // Reverse to chronological order (oldest -> newest) for trend charts
    var games = data.games.slice().reverse();
    var labels = games.map(function (g, idx) {
      return "#" + (idx + 1) + " vs " + (g.opponent || "?");
    });
    var shortLabels = games.map(function (_g, idx) {
      return "G" + (idx + 1);
    });
    var probs = games.map(function (g) { return Number(g.probability) || 0; });
    var acpls = games.map(function (g) { return g.acpl != null ? Number(g.acpl) : null; });
    var top1s = games.map(function (g) { return g.top1_match != null ? Number(g.top1_match) : null; });

    var pointColors = probs.map(function (p) {
      if (p >= 70) return "#c83b3b";
      if (p >= 50) return "#d97332";
      if (p >= 35) return "#bfa136";
      return "#2ea884";
    });

    var thresholdLine = probs.map(function () { return 50; });

    // 1. Suspicion Score Trend Chart
    var trendCtx = document.getElementById("suspicionTrendChart");
    if (trendCtx) {
      chartInstances.trend = new window.Chart(trendCtx, {
        type: "line",
        data: {
          labels: shortLabels,
          datasets: [
            {
              label: "Suspicion %",
              data: probs,
              borderColor: "#1c1d20",
              backgroundColor: "rgba(28, 29, 32, 0.12)",
              borderWidth: 2.5,
              fill: true,
              tension: 0.25,
              pointRadius: games.length > 40 ? 3 : 4.5,
              pointHoverRadius: 6,
              pointBackgroundColor: pointColors,
              pointBorderColor: "#1c1e22",
              pointBorderWidth: 1.5
            },
            {
              label: "50% Threshold (1% FPR)",
              data: thresholdLine,
              borderColor: "#d97332",
              borderDash: [6, 5],
              borderWidth: 1.5,
              pointRadius: 0,
              fill: false
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          plugins: {
            legend: {
              labels: { color: "#1c1e22", font: { family: "Figtree, sans-serif", weight: "600", size: 11 } }
            },
            tooltip: {
              callbacks: {
                title: function (items) {
                  var i = items[0] ? items[0].dataIndex : 0;
                  return labels[i] || "";
                }
              }
            }
          },
          scales: {
            y: {
              min: 0,
              max: 100,
              ticks: { color: "#5c5f66", callback: function (v) { return v + "%"; } },
              grid: { color: "#eae4da" }
            },
            x: {
              ticks: { color: "#5c5f66", maxTicksLimit: 12 },
              grid: { display: false }
            }
          }
        }
      });
    }

    // 2. ACPL vs Top-1 Match Chart
    var accCtx = document.getElementById("accuracyChart");
    if (accCtx) {
      chartInstances.accuracy = new window.Chart(accCtx, {
        type: "line",
        data: {
          labels: shortLabels,
          datasets: [
            {
              label: "Top-1 Match %",
              data: top1s,
              borderColor: "#2ea884",
              backgroundColor: "rgba(46, 168, 132, 0.12)",
              borderWidth: 2,
              tension: 0.25,
              pointRadius: games.length > 40 ? 2 : 3.5,
              yAxisID: "yTop1"
            },
            {
              label: "ACPL (cp)",
              data: acpls,
              borderColor: "#d97332",
              backgroundColor: "rgba(217, 115, 50, 0.12)",
              borderWidth: 2,
              tension: 0.25,
              pointRadius: games.length > 40 ? 2 : 3.5,
              yAxisID: "yAcpl"
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          plugins: {
            legend: {
              labels: { color: "#1c1e22", font: { family: "Figtree, sans-serif", weight: "600", size: 11 } }
            },
            tooltip: {
              callbacks: {
                title: function (items) {
                  var i = items[0] ? items[0].dataIndex : 0;
                  return labels[i] || "";
                }
              }
            }
          },
          scales: {
            yTop1: {
              type: "linear",
              position: "left",
              min: 0,
              max: 100,
              ticks: { color: "#2ea884", callback: function (v) { return v + "%"; } },
              grid: { color: "#eae4da" }
            },
            yAcpl: {
              type: "linear",
              position: "right",
              min: 0,
              ticks: { color: "#d97332" },
              grid: { drawOnChartArea: false }
            },
            x: {
              ticks: { color: "#5c5f66", maxTicksLimit: 10 },
              grid: { display: false }
            }
          }
        }
      });
    }

    // 3. Suspicion Tier Distribution Doughnut
    var distCtx = document.getElementById("distributionChart");
    if (distCtx) {
      var low = 0, mod = 0, elev = 0, high = 0;
      probs.forEach(function (p) {
        if (p >= 70) high += 1;
        else if (p >= 50) elev += 1;
        else if (p >= 35) mod += 1;
        else low += 1;
      });
      chartInstances.dist = new window.Chart(distCtx, {
        type: "doughnut",
        data: {
          labels: ["Low (<35%)", "Moderate (35–49%)", "Elevated (50–69%)", "High (≥70%)"],
          datasets: [{
            data: [low, mod, elev, high],
            backgroundColor: ["#2ea884", "#bfa136", "#d97332", "#c83b3b"],
            borderColor: "#fffdf9",
            borderWidth: 2.5
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "58%",
          plugins: {
            legend: {
              position: "bottom",
              labels: { color: "#1c1e22", padding: 12, font: { family: "Figtree, sans-serif", weight: "600", size: 11 } }
            }
          }
        }
      });
    }
  }

  function render(data) {
    var color = colorFor(data.suspicion);
    document.getElementById("playerName").textContent = "@" + data.username;
    document.getElementById("scoreText").textContent = data.suspicion + "%";
    var badge = document.getElementById("verdict");
    badge.textContent = data.verdict;
    badge.style.background = color;
    badge.style.color = "#ffffff";
    var gauge = document.getElementById("gauge");
    gauge.style.setProperty("--pct", data.suspicion);
    gauge.style.setProperty("--color", color);
    var intervalText = "95% CONFIDENCE INTERVAL: " + data.ci_low + "% TO " + data.ci_high + "%";
    if (data.games_requested && data.games_scored < data.games_requested) {
      intervalText = "[ALL " + data.games_scored + " AVAILABLE RATED GAMES ANALYZED]  " + intervalText;
    }
    document.getElementById("interval").textContent = intervalText;
    
    var scoredText = String(data.games_scored);
    if (data.games_requested && data.games_scored < data.games_requested) {
      scoredText = data.games_scored + " / " + data.games_requested;
    }
    document.getElementById("statScored").textContent = scoredText;
    document.getElementById("statRating").textContent = data.avg_rating;
    document.getElementById("statFlagged").textContent = data.flagged_games;
    document.getElementById("statAcpl").textContent = data.avg_acpl != null ? data.avg_acpl + " CP" : "N/A";
    document.getElementById("statTop1").textContent = data.avg_top1 != null ? data.avg_top1 + "%" : "N/A";
    document.getElementById("statBlunder").textContent = data.avg_blunder_rate != null ? data.avg_blunder_rate + "%" : "N/A";

    var trendsStrip = document.getElementById("trendsStrip");
    if (trendsStrip && data.trends) {
      var l10 = data.trends.L10;
      var l30 = data.trends.L30;
      var l90 = data.trends.L90;
      if (l10 != null || l30 != null || l90 != null) {
        document.getElementById("trendL10").textContent = l10 != null ? l10 + "/100" : "--";
        document.getElementById("trendL30").textContent = l30 != null ? l30 + "/100" : "--";
        document.getElementById("trendL90").textContent = l90 != null ? l90 + "/100" : "--";
        trendsStrip.hidden = false;
      } else {
        trendsStrip.hidden = true;
      }
    }

    var aiCard = document.getElementById("aiCommentaryCard");
    var aiText = document.getElementById("aiCommentaryText");
    if (aiCard && aiText) {
      if (data.ai_commentary) {
        aiText.textContent = data.ai_commentary;
        aiCard.hidden = false;
      } else {
        aiText.textContent = "";
        aiCard.hidden = true;
      }
    }

    var body = document.getElementById("gamesBody");
    body.textContent = "";
    data.games.forEach(function (g) {
      var tr = document.createElement("tr");
      function cell(text) { var td = document.createElement("td"); td.textContent = text; tr.appendChild(td); return td; }
      cell(g.date);
      var opp = document.createElement("td");
      var a = document.createElement("a");
      a.textContent = g.opponent;
      a.href = g.url; a.target = "_blank"; a.rel = "noopener";
      opp.appendChild(a); tr.appendChild(opp);
      cell((g.time_class || "standard").toUpperCase());
      cell(g.rating);
      cell(g.acpl != null ? g.acpl + " cp" : "-");
      cell(g.top1_match != null ? g.top1_match + "%" : "-");
      var td = document.createElement("td");
      var bar = document.createElement("div"); bar.className = "bar";
      var track = document.createElement("div"); track.className = "bar-track";
      var fill = document.createElement("div"); fill.className = "bar-fill";
      fill.style.width = g.probability + "%"; fill.style.background = colorFor(g.probability);
      track.appendChild(fill);
      var num = document.createElement("span"); num.textContent = g.probability + "%";
      bar.appendChild(track); bar.appendChild(num); td.appendChild(bar); tr.appendChild(td);
      body.appendChild(tr);
    });
    if (loading) {
      loading.hidden = true;
      loading.style.display = "none";
    }
    result.hidden = false;
    result.style.display = "";
    renderStatisticalCharts(data);
  }

  var progressTimer = null;
  var progressBar = document.getElementById("progressBar");
  var loadingPercent = document.getElementById("loadingPercent");
  var step3Counter = document.getElementById("step3Counter");
  var step4Counter = document.getElementById("step4Counter");
  var step3Text = document.getElementById("step3Text");
  var step4Text = document.getElementById("step4Text");

  function setStepActive(i) {
    var s = document.getElementById("step" + i);
    if (s) s.className = "step-item active";
  }

  function setStepCompleted(i) {
    var s = document.getElementById("step" + i);
    if (s) s.className = "step-item completed";
  }

  function resetSteps(totalGames, depthVal) {
    [1, 2, 3, 4].forEach(function (i) {
      var s = document.getElementById("step" + i);
      if (s) s.className = i === 1 ? "step-item active" : "step-item";
    });
    if (progressBar) progressBar.style.width = "0%";
    if (loadingPercent) loadingPercent.textContent = "0%";
    if (step3Counter) { step3Counter.textContent = "0 / " + totalGames; step3Counter.hidden = false; }
    if (step4Counter) { step4Counter.textContent = "0 / " + totalGames; step4Counter.hidden = true; }
    if (step3Text) step3Text.textContent = "Evaluating move accuracy with Stockfish 16 Engine (Depth " + (depthVal || 10) + ")...";
    if (step4Text) step4Text.textContent = "Evaluating Hybrid Engine + Timing Model...";
  }

  var catAnim = null;
  function startCatAnimation() {
    var container = document.getElementById("catAnimation");
    if (!container || !window.lottie) return;
    if (!catAnim) {
      catAnim = window.lottie.loadAnimation({
        container: container,
        renderer: "svg",
        loop: true,
        autoplay: true,
        path: "/static/orangecat/animation.json"
      });
    } else {
      catAnim.goToAndPlay(0, true);
    }
  }

  function stopCatAnimation() {
    if (catAnim) {
      catAnim.pause();
      catAnim.goToAndStop(0, true);
    }
  }

  function setCatStatus(text) {
    var el = document.getElementById("catStatusText");
    if (el) el.textContent = text;
  }

  function finishProgressAnimation(callback) {
    if (progressTimer) clearInterval(progressTimer);
    if (callback) callback();
  }

  function showValidationError(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = false;
    errorBox.style.display = "";
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    errorBox.hidden = true; errorBox.style.display = "none";

    var username = usernameInput ? usernameInput.value.trim() : "";
    var cleanUser = username.replace(/^@+/, "").toLowerCase();
    if (!cleanUser) {
      showValidationError("Please enter a valid Chess.com username.");
      return;
    }

    var rawGames = slider.value;
    var gamesCount = Number(rawGames);
    if (rawGames === "" || !Number.isInteger(gamesCount) || gamesCount < 1 || gamesCount > 5000) {
      showValidationError(
        "Invalid number of games selected. Choose between 1 and 5000 games (optimal: 30–50 games of 20–60 moves / 18–144 ply)."
      );
      return;
    }

    var tcVal = getSelectedTimeControl();
    if (
      playerGamesInfo.username === cleanUser &&
      playerGamesInfo.timeControl === tcVal &&
      playerGamesInfo.eligible !== null &&
      gamesCount > playerGamesInfo.eligible
    ) {
      showValidationError(
        "Invalid game count: requested " + gamesCount + " games, but @" + cleanUser +
        " only has " + playerGamesInfo.eligible + " eligible games (optimal: 20–60 moves / 18–144 ply)."
      );
      return;
    }

    result.hidden = true; result.style.display = "none";
    loading.hidden = false; loading.style.display = "";
    button.disabled = true;
    startCatAnimation();
    setCatStatus("INITIALIZING ENGINE PIPELINE...");

    var userEl = document.getElementById("loadingUsername");
    if (userEl) userEl.textContent = "@" + cleanUser + "'s";
    var gamesCountEl = document.getElementById("loadingGamesCount");
    if (gamesCountEl) gamesCountEl.textContent = "0 / " + gamesCount;
    var nodesVal = nodesSlider ? parseInt(nodesSlider.value, 10) : 350000;
    var threadsVal = threadsSlider ? parseInt(threadsSlider.value, 10) : 2;
    var reanalyzeVal = reanalyzeToggle ? reanalyzeToggle.checked : false;
    resetSteps(gamesCount, nodesVal);

    if (window.EventSource) {
      var sseUrl = "/api/analyze/stream?username=" + encodeURIComponent(username)
        + "&games=" + gamesCount
        + "&nodes=" + nodesVal
        + "&threads=" + threadsVal
        + "&time_control=" + encodeURIComponent(tcVal)
        + "&reanalyze=" + (reanalyzeVal ? "true" : "false");
      var es = new EventSource(sseUrl);
      var receivedAnyEvent = false;

      es.onmessage = function (event) {
        receivedAnyEvent = true;
        try {
          var data = JSON.parse(event.data);
          if (data.type === "step") {
            if (data.step === 1) { setStepActive(1); setCatStatus("CONNECTING TO CHESS.COM PUBLIC API..."); }
            else if (data.step === 2) { setStepCompleted(1); setStepActive(2); setCatStatus("STREAMING RATED PGN ARCHIVES..."); }
            else if (data.step === 3) { setStepCompleted(2); setStepActive(3); setCatStatus("STOCKFISH 16 EVALUATING MOVES..."); }
            else if (data.step === 4) { setStepCompleted(3); setStepActive(4); setCatStatus("CALCULATING TACTICAL ANOMALY METRICS..."); }
          } else if (data.type === "progress") {
            var cur = data.current;
            var tot = data.total;
            if (gamesCountEl) gamesCountEl.textContent = cur + " / " + tot;
            setCatStatus("INSPECTING GAME " + cur + " / " + tot + (data.opponent ? " (vs @" + data.opponent + ")" : "") + "...");
            if (step3Counter) {
              step3Counter.textContent = cur + " / " + tot;
              step3Counter.hidden = false;
            }
            if (step4Counter && cur >= tot) {
              step4Counter.textContent = cur + " / " + tot;
              step4Counter.hidden = false;
            }
            if (data.opponent && step3Text) {
              step3Text.textContent = "Evaluating moves vs @" + data.opponent + " (" + cur + "/" + tot + ")...";
            }
            var pct = Math.min(95, Math.max(10, Math.round((cur / tot) * 95)));
            if (progressBar) progressBar.style.width = pct + "%";
            if (loadingPercent) loadingPercent.textContent = pct + "%";

            if (cur >= tot) {
              setStepCompleted(3);
              setStepActive(4);
            } else {
              setStepCompleted(2);
              setStepActive(3);
            }
          } else if (data.type === "done") {
            es.close();
            stopCatAnimation();
            if (loading) { loading.hidden = true; loading.style.display = "none"; }
            finishProgressAnimation(function () {
              if (loading) { loading.hidden = true; loading.style.display = "none"; }
              render(data.result);
              button.disabled = false;
              refreshCacheCount();
            });
          } else if (data.type === "error") {
            es.close();
            stopCatAnimation();
            if (loading) { loading.hidden = true; loading.style.display = "none"; }
            errorBox.textContent = data.error || "Analysis error occurred.";
            errorBox.hidden = false;
            errorBox.style.display = "";
            button.disabled = false;
          }
        } catch (err) {
          console.error("SSE parse error", err);
        }
      };

      es.onerror = function () {
        es.close();
        // If SSE failed before getting events, fallback to POST /api/analyze
        if (!receivedAnyEvent) {
          fallbackPost(username, gamesCount, nodesVal, threadsVal, tcVal, reanalyzeVal);
        } else {
          stopCatAnimation();
          if (loading) { loading.hidden = true; loading.style.display = "none"; }
          errorBox.textContent = "Connection interrupted during analysis. Please try again.";
          errorBox.hidden = false;
          errorBox.style.display = "";
          button.disabled = false;
        }
      };
    } else {
      fallbackPost(username, gamesCount, nodesVal, threadsVal, tcVal, reanalyzeVal);
    }

    function fallbackPost(u, g, n, t, tc, ra) {
      fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: u, games: g, nodes: n, threads: t, time_control: tc, reanalyze: ra })
      })
        .then(function (res) { return res.json().then(function (d) { return { ok: res.ok, data: d }; }); })
        .then(function (r) {
          if (!r.ok) throw new Error(r.data.error || "Something went wrong.");
          finishProgressAnimation(function () {
            stopCatAnimation();
            if (loading) { loading.hidden = true; loading.style.display = "none"; }
            render(r.data);
            button.disabled = false;
            refreshCacheCount();
          });
        })
        .catch(function (err) {
          stopCatAnimation();
          if (loading) { loading.hidden = true; loading.style.display = "none"; }
          errorBox.textContent = err.message;
          errorBox.hidden = false;
          errorBox.style.display = "";
          button.disabled = false;
        });
    }
  });

  function refreshCacheCount() {
    fetch("/api/health")
      .then(function (res) { return res.json(); })
      .then(function (data) {
        if (data && data.cached_games != null) {
          var el = document.getElementById("cachedCount");
          if (el) el.textContent = data.cached_games;
        }
      })
      .catch(function () {});
  }

  // Dev test chips handler
  var testChips = document.querySelectorAll(".test-chip");
  testChips.forEach(function (chip) {
    chip.addEventListener("click", function () {
      var user = chip.dataset.user;
      if (!user) return;
      if (usernameInput) {
        usernameInput.value = user;
        usernameInput.focus();
      }
      testChips.forEach(function (c) { c.classList.remove("active-chip"); });
      chip.classList.add("active-chip");
      schedulePlayerGamesLookup(0);
    });
  });
})();


