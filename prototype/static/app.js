// ==========================================================================
// FAIR SQUARE PROTOTYPE LAB — CLIENT LOGIC & STREAMING ENGINE
// Features: PvP Compare, Move Anomaly Board, XAI Waterfall, AI Arbiter Brief
// ==========================================================================

(function () {
  "use strict";

  // ------------------------------------------------------------------------
  // 1. Theme Switcher (Dark / Light Mode)
  // ------------------------------------------------------------------------
  var htmlEl = document.documentElement;
  var themeBtn = document.getElementById("themeToggleBtn");
  var themeIcon = document.getElementById("themeIcon");
  var themeText = document.getElementById("themeText");

  function applyTheme(theme) {
    htmlEl.setAttribute("data-theme", theme);
    localStorage.setItem("fs_theme", theme);
    if (theme === "dark") {
      themeIcon.className = "bi bi-sun-fill theme-icon";
      themeText.textContent = "LIGHT";
    } else {
      themeIcon.className = "bi bi-moon-stars-fill theme-icon";
      themeText.textContent = "DARK";
    }
  }

  var savedTheme = localStorage.getItem("fs_theme") || "dark";
  applyTheme(savedTheme);

  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var current = htmlEl.getAttribute("data-theme") || "dark";
      applyTheme(current === "dark" ? "light" : "dark");
    });
  }

  // ------------------------------------------------------------------------
  // 2. Simple Markdown Formatter for AI Outputs
  // ------------------------------------------------------------------------
  function formatMarkdown(text) {
    if (!text) return "";
    var html = text
      .replace(/^### (.*$)/gim, '<h3>$1</h3>')
      .replace(/^## (.*$)/gim, '<h3>$1</h3>')
      .replace(/\*\*(.*?)\*\*/gim, '<strong>$1</strong>')
      .replace(/\n\n/gim, '</p><p>')
      .replace(/\n/gim, '<br>');
    return '<p>' + html + '</p>';
  }

  // ------------------------------------------------------------------------
  // 3. Mode Navigation Tabs (Player vs Player vs Single Player)
  // ------------------------------------------------------------------------
  var tabCompare = document.getElementById("tabCompare");
  var tabSingle = document.getElementById("tabSingle");
  var compareWrapper = document.getElementById("compareViewWrapper");
  var singleWrapper = document.getElementById("singleViewWrapper");
  var heroTitle = document.getElementById("heroTitle");
  var heroSub = document.getElementById("heroSub");

  function setMode(mode) {
    if (mode === "single") {
      tabCompare.classList.remove("active");
      tabSingle.classList.add("active");
      compareWrapper.hidden = true;
      singleWrapper.hidden = false;
      heroTitle.innerHTML = 'IS THIS PLAYER <span class="text-bg-yellow">PLAYING FAIR</span> OR <span class="text-bg-pink">CHEATING?</span>';
      heroSub.textContent = "Single player tactical engine audit evaluating centipawn distributions, decision entropy, and Stockfish 16 alignment.";
    } else {
      tabSingle.classList.remove("active");
      tabCompare.classList.add("active");
      singleWrapper.hidden = true;
      compareWrapper.hidden = false;
      heroTitle.innerHTML = 'HEAD-TO-HEAD <span class="text-bg-yellow">TACTICAL</span> <span class="text-bg-pink">DIFFERENTIAL</span>';
      heroSub.textContent = "Directly contrast two Chess.com players side-by-side with explainable feature attribution, move-by-move anomaly inspection, and real-time Stockfish telemetry.";
    }
  }

  if (tabCompare) tabCompare.addEventListener("click", function () { setMode("compare"); });
  if (tabSingle) tabSingle.addEventListener("click", function () { setMode("single"); });

  // ------------------------------------------------------------------------
  // 4. Slider Synchronization
  // ------------------------------------------------------------------------
  var compareSlider = document.getElementById("compareGamesSlider");
  var compareValue = document.getElementById("compareGamesValue");
  if (compareSlider && compareValue) {
    function syncCompareSlider() {
      compareValue.textContent = compareSlider.value + " GAMES";
    }
    compareSlider.addEventListener("input", syncCompareSlider);
    syncCompareSlider();
  }

  var singleSlider = document.getElementById("singleGamesSlider");
  var singleValue = document.getElementById("singleGamesValue");
  if (singleSlider && singleValue) {
    function syncSingleSlider() {
      singleValue.textContent = singleSlider.value + " GAMES";
    }
    singleSlider.addEventListener("input", syncSingleSlider);
    syncSingleSlider();
  }

  // ------------------------------------------------------------------------
  // 5. Quick Presets & Suggestion Chips
  // ------------------------------------------------------------------------
  var playerAInput = document.getElementById("playerAInput");
  var playerBInput = document.getElementById("playerBInput");

  document.querySelectorAll(".compare-preset-card").forEach(function (card) {
    card.addEventListener("click", function () {
      var a = this.getAttribute("data-a");
      var b = this.getAttribute("data-b");
      if (playerAInput) playerAInput.value = a;
      if (playerBInput) playerBInput.value = b;
      var cardA = document.querySelector(".player-a-card");
      var cardB = document.querySelector(".player-b-card");
      if (cardA && cardB) {
        cardA.style.transform = "scale(1.02)";
        cardB.style.transform = "scale(1.02)";
        setTimeout(function () {
          cardA.style.transform = "";
          cardB.style.transform = "";
        }, 200);
      }
    });
  });

  document.querySelectorAll(".mini-chip").forEach(function (chip) {
    chip.addEventListener("click", function () {
      var target = this.getAttribute("data-target");
      var user = this.getAttribute("data-user");
      if (target === "playerA" && playerAInput) playerAInput.value = user;
      if (target === "playerB" && playerBInput) playerBInput.value = user;
    });
  });

  var singleUsername = document.getElementById("singleUsername");
  document.querySelectorAll("[data-single-user]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      if (singleUsername) singleUsername.value = this.getAttribute("data-single-user");
    });
  });

  // ------------------------------------------------------------------------
  // 6. Utility: Color mapping for suspicion scores
  // ------------------------------------------------------------------------
  function colorFor(score) {
    if (score < 35) return "var(--good)";
    if (score < 50) return "var(--warn)";
    return "var(--bad)";
  }

  // ------------------------------------------------------------------------
  // 7. FEATURE 2: Explainable AI (XAI) Waterfall Rendering
  // ------------------------------------------------------------------------
  function renderXaiWaterfall(containerId, waterfallData) {
    var container = document.getElementById(containerId);
    if (!container || !waterfallData || !waterfallData.contributions) return;

    container.innerHTML = "";
    var list = waterfallData.contributions;

    list.forEach(function (item) {
      var row = document.createElement("div");
      row.className = "wf-item";

      var isSusp = item.impact > 0;
      var sign = isSusp ? "+" : "";
      var badgeClass = isSusp ? "impact-suspicious" : "impact-clean";
      var fillClass = isSusp ? "fill-suspicious" : "fill-clean";
      var barPct = Math.min(100, Math.max(12, Math.abs(item.impact) * 2.8));

      var header = document.createElement("div");
      header.className = "wf-item-header";

      var title = document.createElement("span");
      title.className = "wf-item-title";
      title.innerHTML = '<i class="bi ' + (isSusp ? 'bi-caret-up-fill' : 'bi-caret-down-fill') + ' me-1"></i>' +
                        item.name + ' (' + item.value + ')';

      var badge = document.createElement("span");
      badge.className = "wf-impact-badge " + badgeClass;
      badge.textContent = sign + item.impact + "% IMPACT";

      header.appendChild(title);
      header.appendChild(badge);

      var barWrap = document.createElement("div");
      barWrap.className = "wf-bar-wrapper";

      var barFill = document.createElement("div");
      barFill.className = "wf-bar-fill " + fillClass;
      barFill.style.width = barPct + "%";
      barWrap.appendChild(barFill);

      var desc = document.createElement("p");
      desc.className = "wf-item-desc";
      desc.textContent = item.desc;

      row.appendChild(header);
      row.appendChild(barWrap);
      row.appendChild(desc);
      container.appendChild(row);
    });
  }

  // ------------------------------------------------------------------------
  // 8. Player vs Player Compare Streaming & Rendering
  // ------------------------------------------------------------------------
  var compareForm = document.getElementById("compareForm");
  var compareLoading = document.getElementById("compareLoading");
  var compareResult = document.getElementById("compareResult");
  var compareError = document.getElementById("compareError");
  var compareSubmitBtn = document.getElementById("compareSubmitBtn");
  var compareEventSource = null;
  var currentCompareData = null;

  if (compareForm) {
    compareForm.addEventListener("submit", function (e) {
      e.preventDefault();
      var userA = (playerAInput.value || "").trim();
      var userB = (playerBInput.value || "").trim();
      var games = compareSlider ? compareSlider.value : 20;

      if (!userA || !userB) {
        showCompareError("Please enter usernames for both Player A and Player B.");
        return;
      }
      if (userA.toLowerCase() === userB.toLowerCase()) {
        showCompareError("Please enter two distinct usernames to compare.");
        return;
      }

      if (compareEventSource) compareEventSource.close();

      compareError.hidden = true;
      compareResult.hidden = true;
      compareLoading.hidden = false;
      compareSubmitBtn.disabled = true;

      document.getElementById("progUserA").textContent = "@" + userA;
      document.getElementById("progUserB").textContent = "@" + userB;
      document.getElementById("progBarA").style.width = "0%";
      document.getElementById("progBarB").style.width = "0%";
      document.getElementById("progCountA").textContent = "0 / " + games + " games";
      document.getElementById("progCountB").textContent = "0 / " + games + " games";
      document.getElementById("progOppA").textContent = "-";
      document.getElementById("progOppB").textContent = "-";

      var url = "/api/compare/stream?player_a=" + encodeURIComponent(userA) +
                "&player_b=" + encodeURIComponent(userB) +
                "&games=" + encodeURIComponent(games);

      compareEventSource = new EventSource(url);

      compareEventSource.onmessage = function (ev) {
        var msg;
        try { msg = JSON.parse(ev.data); } catch (err) { return; }

        if (msg.type === "compare_step") {
          document.getElementById("compareStatusText").textContent = msg.text || "Analyzing...";
        } else if (msg.type === "compare_progress") {
          var p = msg.player;
          var cur = msg.current || 0;
          var tot = msg.total || games;
          var pct = Math.round((cur / tot) * 100);

          if (p === "A") {
            document.getElementById("progBarA").style.width = pct + "%";
            document.getElementById("progCountA").textContent = cur + " / " + tot + " games";
            if (msg.opponent) document.getElementById("progOppA").textContent = "vs " + msg.opponent;
          } else if (p === "B") {
            document.getElementById("progBarB").style.width = pct + "%";
            document.getElementById("progCountB").textContent = cur + " / " + tot + " games";
            if (msg.opponent) document.getElementById("progOppB").textContent = "vs " + msg.opponent;
          }
        } else if (msg.type === "compare_done") {
          compareEventSource.close();
          compareEventSource = null;
          compareLoading.hidden = true;
          compareSubmitBtn.disabled = false;
          renderCompareDashboard(msg.player_a, msg.player_b, msg.differential);
        } else if (msg.type === "error") {
          compareEventSource.close();
          compareEventSource = null;
          showCompareError(msg.error || "An error occurred during comparison.");
        }
      };

      compareEventSource.onerror = function () {
        if (compareEventSource) {
          compareEventSource.close();
          compareEventSource = null;
        }
        showCompareError("Connection to analysis stream lost. Please try again.");
      };
    });
  }

  function showCompareError(msg) {
    compareLoading.hidden = true;
    compareError.textContent = msg;
    compareError.hidden = false;
    compareSubmitBtn.disabled = false;
  }

  function renderCompareDashboard(resA, resB, diff) {
    currentCompareData = { player_a: resA, player_b: resB, differential: diff };

    // 1. Confrontation Banner
    var banner = document.getElementById("confrontationBanner");
    var heading = document.getElementById("bannerHeading");
    var sub = document.getElementById("bannerSub");
    var icon = document.getElementById("bannerIcon");

    if (Math.abs(diff.diff_suspicion) >= 30.0) {
      banner.style.borderLeftColor = "var(--bad)";
      icon.innerHTML = '<i class="bi bi-shield-exclamation text-bad"></i>';
      heading.textContent = "SIGNIFICANT ANOMALY DISPARITY DETECTED";
    } else if (Math.abs(diff.diff_suspicion) >= 15.0) {
      banner.style.borderLeftColor = "var(--warn)";
      icon.innerHTML = '<i class="bi bi-exclamation-triangle-fill text-warn"></i>';
      heading.textContent = "MODERATE TACTICAL DIVERGENCE";
    } else {
      banner.style.borderLeftColor = "var(--good)";
      icon.innerHTML = '<i class="bi bi-shield-check text-good"></i>';
      heading.textContent = "STATISTICALLY COMPARABLE PLAYERS";
    }
    sub.textContent = diff.summary;

    // 2. Player A Gauge & Card
    var colorA = colorFor(resA.suspicion);
    document.getElementById("resNameA").textContent = "@" + resA.username;
    document.getElementById("resRatingA").textContent = resA.avg_rating + " ELO (AVG)";
    document.getElementById("scoreTextA").textContent = resA.suspicion + "%";
    var gaugeA = document.getElementById("gaugeA");
    gaugeA.style.setProperty("--pct", resA.suspicion);
    gaugeA.style.setProperty("--color", colorA);
    var verdA = document.getElementById("resVerdictA");
    verdA.textContent = resA.verdict;
    verdA.style.background = colorA;
    document.getElementById("resIntervalA").textContent = "95% CI: [" + resA.ci_low + "% - " + resA.ci_high + "%]";

    // 3. Player B Gauge & Card
    var colorB = colorFor(resB.suspicion);
    document.getElementById("resNameB").textContent = "@" + resB.username;
    document.getElementById("resRatingB").textContent = resB.avg_rating + " ELO (AVG)";
    document.getElementById("scoreTextB").textContent = resB.suspicion + "%";
    var gaugeB = document.getElementById("gaugeB");
    gaugeB.style.setProperty("--pct", resB.suspicion);
    gaugeB.style.setProperty("--color", colorB);
    var verdB = document.getElementById("resVerdictB");
    verdB.textContent = resB.verdict;
    verdB.style.background = colorB;
    document.getElementById("resIntervalB").textContent = "95% CI: [" + resB.ci_low + "% - " + resB.ci_high + "%]";

    // 4. Center Delta Card
    var sign = diff.diff_suspicion > 0 ? "+" : (diff.diff_suspicion < 0 ? "-" : "±");
    document.getElementById("deltaSign").textContent = sign;
    document.getElementById("deltaValue").textContent = Math.abs(diff.diff_suspicion) + "%";
    document.getElementById("deltaSubText").textContent =
      diff.diff_suspicion > 0 ? ("@" + resB.username + " is more suspicious") :
      (diff.diff_suspicion < 0 ? ("@" + resA.username + " is more suspicious") : "Equal suspicion rating");

    document.getElementById("deltaTop1").textContent = (diff.diff_top1 > 0 ? "+" : "") + diff.diff_top1 + "%";
    document.getElementById("deltaAcpl").textContent = (diff.diff_acpl > 0 ? "+" : "") + diff.diff_acpl + " cp";
    document.getElementById("deltaBlunder").textContent = (diff.diff_blunder_rate > 0 ? "+" : "") + diff.diff_blunder_rate + "%";

    // 5. FEATURE 2: Render Dual XAI Waterfalls
    document.getElementById("wfUserA").textContent = "@" + resA.username;
    document.getElementById("wfUserB").textContent = "@" + resB.username;
    renderXaiWaterfall("waterfallBarsA", diff.waterfall_a || resA.xai_waterfall);
    renderXaiWaterfall("waterfallBarsB", diff.waterfall_b || resB.xai_waterfall);

    // Reset AI Brief Box
    var aiBox = document.getElementById("aiBriefBoxCompare");
    if (aiBox) aiBox.hidden = true;

    // 6. Metric Battle Breakdown Bars
    var acplA = resA.avg_acpl != null ? resA.avg_acpl : 40.0;
    var acplB = resB.avg_acpl != null ? resB.avg_acpl : 40.0;
    document.getElementById("barValAcplA").textContent = acplA + " CP";
    document.getElementById("barValAcplB").textContent = acplB + " CP";
    var invA = 1.0 / Math.max(10.0, acplA);
    var invB = 1.0 / Math.max(10.0, acplB);
    var totInv = invA + invB;
    document.getElementById("barAcplA").style.width = Math.round((invA / totInv) * 100) + "%";
    document.getElementById("barAcplB").style.width = Math.round((invB / totInv) * 100) + "%";

    var top1A = resA.avg_top1 != null ? resA.avg_top1 : 40.0;
    var top1B = resB.avg_top1 != null ? resB.avg_top1 : 40.0;
    document.getElementById("barValTop1A").textContent = top1A + "%";
    document.getElementById("barValTop1B").textContent = top1B + "%";
    var totTop1 = (top1A + top1B) || 1;
    document.getElementById("barTop1A").style.width = Math.round((top1A / totTop1) * 100) + "%";
    document.getElementById("barTop1B").style.width = Math.round((top1B / totTop1) * 100) + "%";

    var blA = resA.avg_blunder_rate != null ? resA.avg_blunder_rate : 10.0;
    var blB = resB.avg_blunder_rate != null ? resB.avg_blunder_rate : 10.0;
    document.getElementById("barValBlunderA").textContent = blA + "%";
    document.getElementById("barValBlunderB").textContent = blB + "%";
    var totBl = (blA + blB) || 1;
    document.getElementById("barBlunderA").style.width = Math.round((blA / totBl) * 100) + "%";
    document.getElementById("barBlunderB").style.width = Math.round((blB / totBl) * 100) + "%";

    var bayesA = resA.bayes_confidence != null ? resA.bayes_confidence : 1.0;
    var bayesB = resB.bayes_confidence != null ? resB.bayes_confidence : 1.0;
    document.getElementById("barValBayesA").textContent = bayesA + "%";
    document.getElementById("barValBayesB").textContent = bayesB + "%";
    var totBayes = (bayesA + bayesB) || 1;
    document.getElementById("barBayesA").style.width = Math.round((bayesA / totBayes) * 100) + "%";
    document.getElementById("barBayesB").style.width = Math.round((bayesB / totBayes) * 100) + "%";

    // 7. Comparative Game Tables with Inspect Buttons
    document.getElementById("tabUserA").textContent = "@" + resA.username;
    document.getElementById("tabUserB").textContent = "@" + resB.username;
    populateGamesTable("gamesBodyA", resA.games || [], resA.username);
    populateGamesTable("gamesBodyB", resB.games || [], resB.username);

    compareResult.hidden = false;
    compareResult.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // Handle AI Arbiter Brief Button (Compare Mode)
  var btnAiBriefCompare = document.getElementById("btnAiBriefCompare");
  if (btnAiBriefCompare) {
    btnAiBriefCompare.addEventListener("click", function () {
      if (!currentCompareData) return;
      btnAiBriefCompare.disabled = true;
      btnAiBriefCompare.innerHTML = '<i class="bi bi-hourglass-split me-1"></i> <span>GENERATING AI ARBITER BRIEF (LLAMA 3.3)...</span>';

      fetch("/api/ai/arbiter-brief", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "compare",
          player_a: currentCompareData.player_a,
          player_b: currentCompareData.player_b,
          differential: currentCompareData.differential,
        }),
      })
        .then(function (r) { return r.json(); })
        .then(function (data) {
          btnAiBriefCompare.disabled = false;
          btnAiBriefCompare.innerHTML = '<i class="bi bi-stars me-1"></i> <span>RE-GENERATE ARBITER BRIEF</span>';
          if (data.brief) {
            document.getElementById("aiBriefTextCompare").innerHTML = formatMarkdown(data.brief);
            document.getElementById("aiBriefBoxCompare").hidden = false;
          } else {
            alert(data.error || "Unable to generate AI brief.");
          }
        })
        .catch(function (err) {
          btnAiBriefCompare.disabled = false;
          btnAiBriefCompare.innerHTML = '<i class="bi bi-stars me-1"></i> <span>GENERATE COMPARATIVE ARBITER REPORT</span>';
          alert("Error: " + err.message);
        });
    });
  }

  function populateGamesTable(tbodyId, games, username) {
    var tbody = document.getElementById(tbodyId);
    if (!tbody) return;
    tbody.innerHTML = "";
    games.forEach(function (g) {
      var tr = document.createElement("tr");

      var tdDate = document.createElement("td");
      tdDate.textContent = g.date || "-";
      tr.appendChild(tdDate);

      var tdOpp = document.createElement("td");
      if (g.url) {
        var a = document.createElement("a");
        a.textContent = g.opponent || "Opponent";
        a.href = g.url;
        a.target = "_blank";
        a.rel = "noopener";
        a.style.color = "var(--accent-cyan)";
        a.style.textDecoration = "none";
        tdOpp.appendChild(a);
      } else {
        tdOpp.textContent = g.opponent || "Opponent";
      }
      tr.appendChild(tdOpp);

      var tdSpeed = document.createElement("td");
      tdSpeed.textContent = (g.time_class || "standard").toUpperCase();
      tr.appendChild(tdSpeed);

      var tdRating = document.createElement("td");
      tdRating.textContent = g.rating || "-";
      tr.appendChild(tdRating);

      var tdAcpl = document.createElement("td");
      tdAcpl.textContent = g.acpl != null ? g.acpl + " cp" : "-";
      tr.appendChild(tdAcpl);

      var tdTop1 = document.createElement("td");
      tdTop1.textContent = g.top1_match != null ? g.top1_match + "%" : "-";
      tr.appendChild(tdTop1);

      var tdProb = document.createElement("td");
      var pColor = colorFor(g.probability);
      tdProb.textContent = g.probability + "%";
      tdProb.style.color = pColor;
      tdProb.style.fontWeight = "900";
      tr.appendChild(tdProb);

      var tdAction = document.createElement("td");
      var btnGroup = document.createElement("div");
      btnGroup.className = "action-btn-group";

      var inspBtn = document.createElement("button");
      inspBtn.className = "inspect-btn neo-box-sm";
      inspBtn.innerHTML = '<i class="bi bi-search me-1"></i> Inspect';
      inspBtn.title = "Open interactive inspector (full screen)";
      inspBtn.addEventListener("click", function () {
        openAnomalyBoard(g.url, username, g.opponent);
      });
      btnGroup.appendChild(inspBtn);

      var tabLink = document.createElement("a");
      tabLink.className = "inspect-tab-icon-btn neo-box-sm";
      tabLink.href = "/inspect?url=" + encodeURIComponent(g.url) + 
                     "&username=" + encodeURIComponent(username) + 
                     "&opponent=" + encodeURIComponent(g.opponent || "");
      tabLink.target = "_blank";
      tabLink.title = "Open inspector in a separate browser tab";
      tabLink.innerHTML = '<i class="bi bi-box-arrow-up-right"></i>';
      btnGroup.appendChild(tabLink);

      tdAction.appendChild(btnGroup);
      tr.appendChild(tdAction);

      tbody.appendChild(tr);
    });
  }

  // Table Tabs toggle
  var btnTableA = document.getElementById("btnTableA");
  var btnTableB = document.getElementById("btnTableB");
  var wrapperA = document.getElementById("tableWrapperA");
  var wrapperB = document.getElementById("tableWrapperB");

  if (btnTableA && btnTableB) {
    btnTableA.addEventListener("click", function () {
      btnTableA.classList.add("active");
      btnTableB.classList.remove("active");
      wrapperA.hidden = false;
      wrapperB.hidden = true;
    });
    btnTableB.addEventListener("click", function () {
      btnTableB.classList.add("active");
      btnTableA.classList.remove("active");
      wrapperB.hidden = false;
      wrapperA.hidden = true;
    });
  }

  // ------------------------------------------------------------------------
  // 9. Single Player Form & Streaming
  // ------------------------------------------------------------------------
  var singleForm = document.getElementById("singleForm");
  var singleLoading = document.getElementById("singleLoading");
  var singleResult = document.getElementById("singleResult");
  var singleError = document.getElementById("singleError");
  var singleSubmitBtn = document.getElementById("singleSubmitBtn");
  var singleEventSource = null;
  var currentSingleData = null;

  if (singleForm) {
    singleForm.addEventListener("submit", function (e) {
      e.preventDefault();
      var username = (singleUsername.value || "").trim();
      var games = singleSlider ? singleSlider.value : 20;

      if (!username) {
        showSingleError("Please enter a Chess.com username.");
        return;
      }

      if (singleEventSource) singleEventSource.close();

      singleError.hidden = true;
      singleResult.hidden = true;
      singleLoading.hidden = false;
      singleSubmitBtn.disabled = true;

      var url = "/api/analyze/stream?username=" + encodeURIComponent(username) +
                "&games=" + encodeURIComponent(games);

      singleEventSource = new EventSource(url);

      singleEventSource.onmessage = function (ev) {
        var msg;
        try { msg = JSON.parse(ev.data); } catch (err) { return; }

        if (msg.type === "step") {
          document.getElementById("singleLoadingCaption").textContent = msg.text || "Analyzing...";
        } else if (msg.type === "progress") {
          var cur = msg.current || 0;
          var tot = msg.total || games;
          var pct = Math.round((cur / tot) * 100);
          document.getElementById("singleProgressBar").style.width = pct + "%";
          document.getElementById("singleLoadingCaption").textContent =
            "Evaluating " + cur + " / " + tot + " games with Stockfish 16...";
        } else if (msg.type === "done") {
          singleEventSource.close();
          singleEventSource = null;
          singleLoading.hidden = true;
          singleSubmitBtn.disabled = false;
          renderSingleResult(msg.result);
        } else if (msg.type === "error") {
          singleEventSource.close();
          singleEventSource = null;
          showSingleError(msg.error || "An error occurred.");
        }
      };

      singleEventSource.onerror = function () {
        if (singleEventSource) {
          singleEventSource.close();
          singleEventSource = null;
        }
        showSingleError("Connection to analysis stream lost.");
      };
    });
  }

  function showSingleError(msg) {
    singleLoading.hidden = true;
    singleError.textContent = msg;
    singleError.hidden = false;
    singleSubmitBtn.disabled = false;
  }

  function renderSingleResult(data) {
    currentSingleData = data;
    var color = colorFor(data.suspicion);
    document.getElementById("singlePlayerName").textContent = "@" + data.username;
    document.getElementById("singleScoreText").textContent = data.suspicion + "%";
    var badge = document.getElementById("singleVerdict");
    badge.textContent = data.verdict;
    badge.style.background = color;
    badge.style.color = "#000";

    var gauge = document.getElementById("singleGauge");
    gauge.style.setProperty("--pct", data.suspicion);
    gauge.style.setProperty("--color", color);

    document.getElementById("singleInterval").textContent =
      "95% CONFIDENCE INTERVAL: [" + data.ci_low + "% - " + data.ci_high + "%]";

    document.getElementById("singleStatScored").textContent = data.games_scored;
    document.getElementById("singleStatRating").textContent = data.avg_rating;
    document.getElementById("singleStatFlagged").textContent = data.flagged_games;
    document.getElementById("singleStatAcpl").textContent = data.avg_acpl != null ? data.avg_acpl + " CP" : "-";
    document.getElementById("singleStatTop1").textContent = data.avg_top1 != null ? data.avg_top1 + "%" : "-";
    document.getElementById("singleStatBlunder").textContent = data.avg_blunder_rate != null ? data.avg_blunder_rate + "%" : "-";

    // Reset AI Box
    var aiBox = document.getElementById("aiBriefBoxSingle");
    if (aiBox) aiBox.hidden = true;

    // FEATURE 2: Render Single XAI Waterfall
    renderXaiWaterfall("singleWaterfallBars", data.xai_waterfall);

    populateGamesTable("singleGamesBody", data.games || [], data.username);
    singleResult.hidden = false;
    singleResult.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // Handle AI Arbiter Brief Button (Single Mode)
  var btnAiBriefSingle = document.getElementById("btnAiBriefSingle");
  if (btnAiBriefSingle) {
    btnAiBriefSingle.addEventListener("click", function () {
      if (!currentSingleData) return;
      btnAiBriefSingle.disabled = true;
      btnAiBriefSingle.innerHTML = '<i class="bi bi-hourglass-split me-1"></i> <span>GENERATING ARBITER BRIEF (LLAMA 3.3)...</span>';

      fetch("/api/ai/arbiter-brief", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "single",
          player: currentSingleData,
        }),
      })
        .then(function (r) { return r.json(); })
        .then(function (data) {
          btnAiBriefSingle.disabled = false;
          btnAiBriefSingle.innerHTML = '<i class="bi bi-stars me-1"></i> <span>RE-GENERATE ARBITER BRIEF</span>';
          if (data.brief) {
            document.getElementById("aiBriefTextSingle").innerHTML = formatMarkdown(data.brief);
            document.getElementById("aiBriefBoxSingle").hidden = false;
          } else {
            alert(data.error || "Unable to generate AI brief.");
          }
        })
        .catch(function (err) {
          btnAiBriefSingle.disabled = false;
          btnAiBriefSingle.innerHTML = '<i class="bi bi-stars me-1"></i> <span>GENERATE ARBITER BRIEF</span>';
          alert("Error: " + err.message);
        });
    });
  }

  // ========================================================================
  // 10. FEATURE 1: INTERACTIVE MOVE-BY-MOVE ANOMALY BOARD ENGINE
  // ========================================================================
  var boardModal = document.getElementById("boardModal");
  var modalCloseBtn = document.getElementById("modalCloseBtn");
  var boardContainer = document.getElementById("chessboard");

  var btnFirst = document.getElementById("btnFirst");
  var btnPrev = document.getElementById("btnPrev");
  var btnNext = document.getElementById("btnNext");
  var btnLast = document.getElementById("btnLast");
  var btnPlay = document.getElementById("btnPlay");
  var btnAiCoach = document.getElementById("btnAiCoach");

  var activeGameData = null;
  var currentPlyIndex = 0;
  var playTimer = null;

  var PIECE_SVG_MAP = {
    'P': 'wP', 'N': 'wN', 'B': 'wB', 'R': 'wR', 'Q': 'wQ', 'K': 'wK',
    'p': 'bP', 'n': 'bN', 'b': 'bB', 'r': 'bR', 'q': 'bQ', 'k': 'bK'
  };

  var modalCloseIconBtn = document.getElementById("modalCloseIconBtn");
  var modalNewTabBtn = document.getElementById("modalNewTabBtn");

  if (modalCloseBtn) modalCloseBtn.addEventListener("click", closeAnomalyBoard);
  if (modalCloseIconBtn) modalCloseIconBtn.addEventListener("click", closeAnomalyBoard);
  if (boardModal) {
    boardModal.addEventListener("click", function (e) {
      if (e.target === boardModal) closeAnomalyBoard();
    });
  }

  function closeAnomalyBoard() {
    if (window.INSPECT_PAGE_DATA && window.INSPECT_PAGE_DATA.url) {
      window.location.href = "/";
      return;
    }
    if (playTimer) clearInterval(playTimer);
    playTimer = null;
    if (btnPlay) btnPlay.innerHTML = '<i class="bi bi-play-fill me-1"></i> <span>Play</span>';
    if (boardModal) {
      boardModal.hidden = true;
      boardModal.style.display = "none";
    }
  }

  function openAnomalyBoard(url, username, opponent) {
    if (!boardModal) return;
    boardModal.hidden = false;
    boardModal.style.display = "flex";

    if (modalNewTabBtn) {
      modalNewTabBtn.href = "/inspect?url=" + encodeURIComponent(url) +
                            "&username=" + encodeURIComponent(username) +
                            "&opponent=" + encodeURIComponent(opponent || "");
    }

    var titleEl = document.getElementById("modalGameTitle");
    if (titleEl) titleEl.textContent = "INSPECTING @" + username + " vs @" + (opponent || "Opponent");
    var subEl = document.getElementById("modalGameSub");
    if (subEl) subEl.textContent = "Analyzing game moves with Stockfish 16 Engine...";
    if (boardContainer) {
      boardContainer.innerHTML = '<div style="display:flex;align-items:center;justify-content:center;height:100%;font-weight:800;color:var(--text-muted);">Calculating move entropy...</div>';
    }

    fetch("/api/game/inspect?url=" + encodeURIComponent(url) + "&username=" + encodeURIComponent(username))
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data.error) {
          boardContainer.innerHTML = '<div style="color:var(--bad);padding:20px;font-weight:800;">' + data.error + '</div>';
          return;
        }
        activeGameData = data;
        document.getElementById("modalGameSub").textContent =
          data.white + " vs " + data.black + " (" + data.moves.length + " plies) | " +
          data.summary.anomaly_count + " Anomaly Moves Caught";

        renderMoveHistoryList(data.moves);
        var firstAnomalyIdx = data.moves.findIndex(function (m) { return m.tag === "anomaly"; });
        currentPlyIndex = firstAnomalyIdx !== -1 ? firstAnomalyIdx : Math.min(10, data.moves.length - 1);
        displayPly(currentPlyIndex);
      })
      .catch(function (err) {
        boardContainer.innerHTML = '<div style="color:var(--bad);padding:20px;font-weight:800;">Error: ' + err.message + '</div>';
      });
  }

  function parseFenBoard(fen) {
    if (!fen) return [];
    var boardPart = fen.split(" ")[0];
    var rows = boardPart.split("/");
    var grid = [];
    rows.forEach(function (r) {
      var rowPieces = [];
      for (var i = 0; i < r.length; i++) {
        var ch = r[i];
        if (ch >= '1' && ch <= '8') {
          var emptyCount = parseInt(ch, 10);
          for (var e = 0; e < emptyCount; e++) rowPieces.push(null);
        } else {
          rowPieces.push(ch);
        }
      }
      grid.push(rowPieces);
    });
    return grid;
  }

  function uciToCoords(uci) {
    if (!uci || uci.length < 4) return null;
    var f1 = uci.charCodeAt(0) - 97;
    var r1 = 8 - parseInt(uci[1], 10);
    var f2 = uci.charCodeAt(2) - 97;
    var r2 = 8 - parseInt(uci[3], 10);
    return { from: { r: r1, f: f1 }, to: { r: r2, f: f2 } };
  }

  function renderChessboard(fen, uciMove, moveTag) {
    if (!boardContainer) return;
    boardContainer.innerHTML = "";
    var grid = parseFenBoard(fen);
    var moveCoords = uciToCoords(uciMove);

    var files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
    var ranks = ['8', '7', '6', '5', '4', '3', '2', '1'];

    for (var r = 0; r < 8; r++) {
      for (var f = 0; f < 8; f++) {
        var sq = document.createElement("div");
        var isLight = (r + f) % 2 === 0;
        sq.className = "sq " + (isLight ? "sq-light" : "sq-dark");

        if (moveCoords) {
          if (moveCoords.from.r === r && moveCoords.from.f === f) {
            sq.classList.add("sq-from");
          }
          if (moveCoords.to.r === r && moveCoords.to.f === f) {
            sq.classList.add("sq-to");
            if (moveTag === "anomaly") sq.classList.add("sq-anomaly");
            if (moveTag === "blunder") sq.classList.add("sq-blunder");
          }
        }

        if (r === 7) {
          var fLabel = document.createElement("span");
          fLabel.className = "sq-coord sq-coord-file";
          fLabel.textContent = files[f];
          sq.appendChild(fLabel);
        }
        if (f === 0) {
          var rLabel = document.createElement("span");
          rLabel.className = "sq-coord sq-coord-rank";
          rLabel.textContent = ranks[r];
          sq.appendChild(rLabel);
        }

        var pieceChar = grid[r] ? grid[r][f] : null;
        if (pieceChar && PIECE_SVG_MAP[pieceChar]) {
          var pImg = document.createElement("img");
          pImg.className = "piece-img";
          pImg.src = "/static/pieces/" + PIECE_SVG_MAP[pieceChar] + ".svg";
          pImg.alt = pieceChar;
          pImg.draggable = false;
          sq.appendChild(pImg);
        }

        boardContainer.appendChild(sq);
      }
    }
  }

  function displayPly(index) {
    if (!activeGameData || !activeGameData.moves || activeGameData.moves.length === 0) return;
    currentPlyIndex = Math.max(0, Math.min(index, activeGameData.moves.length - 1));
    var m = activeGameData.moves[currentPlyIndex];

    renderChessboard(m.fen, m.uci, m.tag);

    var titleText = "Move " + m.move_num + " (" + (m.turn === "white" ? "White" : "Black") + "): " + m.san;
    document.getElementById("activeMoveNum").textContent = titleText;

    var pill = document.getElementById("activeMoveTagPill");
    pill.className = "tag-pill tag-" + m.tag;
    if (m.tag === "anomaly") pill.innerHTML = '<i class="bi bi-circle-fill me-1"></i> ANOMALY MOVE (STOCKFISH TOP-1)';
    else if (m.tag === "forced") pill.innerHTML = '<i class="bi bi-circle-fill me-1"></i> FORCED / RECAPTURE';
    else if (m.tag === "blunder") pill.innerHTML = '<i class="bi bi-circle-fill me-1"></i> TACTICAL BLUNDER';
    else if (m.tag === "decided") pill.innerHTML = '<i class="bi bi-circle-fill me-1"></i> DECIDED POSITION';
    else pill.innerHTML = '<i class="bi bi-circle-fill me-1"></i> NATURAL HUMAN MOVE';

    var evalStr = m.score_cp != null ? (m.score_cp > 0 ? "+" : "") + (m.score_cp / 100).toFixed(2) : "-";
    document.getElementById("activeEval").textContent = evalStr;
    document.getElementById("activeLoss").textContent = m.loss_cp != null ? m.loss_cp + " CP" : "0 CP";
    document.getElementById("activeEntropy").textContent = m.entropy != null ? m.entropy : "0.00";

    document.getElementById("activeMoveReason").textContent = m.reason || "";

    // Reset AI coach bubble on move change
    var coachBox = document.getElementById("aiCoachBox");
    if (coachBox) coachBox.hidden = true;

    // Highlight active chip in move list
    document.querySelectorAll(".move-chip").forEach(function (chip) {
      chip.classList.remove("active-chip");
    });
    var activeChip = document.getElementById("moveChip_" + currentPlyIndex);
    if (activeChip) {
      activeChip.classList.add("active-chip");
      activeChip.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  // Handle AI Forensic Coach button click on active move
  if (btnAiCoach) {
    btnAiCoach.addEventListener("click", function () {
      if (!activeGameData || !activeGameData.moves) return;
      var m = activeGameData.moves[currentPlyIndex];
      btnAiCoach.disabled = true;
      btnAiCoach.innerHTML = '<i class="bi bi-hourglass-split me-1"></i> <span>ANALYZING TACTICAL DIFFICULTY (LLAMA 3.3)...</span>';

      fetch("/api/ai/explain-move", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fen: m.fen_before,
          san: m.san,
          entropy: m.entropy || 0.0,
          loss_cp: m.loss_cp || 0.0,
          score_cp: m.score_cp || 0,
          rating: 1450,
        }),
      })
        .then(function (r) { return r.json(); })
        .then(function (data) {
          btnAiCoach.disabled = false;
          btnAiCoach.innerHTML = '<i class="bi bi-cpu-fill me-1"></i> <span>ASK AI FORENSIC COACH: WHY IS THIS MOVE SUPERHUMAN?</span>';
          if (data.explanation) {
            document.getElementById("aiCoachText").textContent = data.explanation;
            document.getElementById("aiCoachBox").hidden = false;
          } else {
            alert(data.error || "Unable to generate AI explanation.");
          }
        })
        .catch(function (err) {
          btnAiCoach.disabled = false;
          btnAiCoach.innerHTML = '<i class="bi bi-cpu-fill me-1"></i> <span>ASK AI FORENSIC COACH: WHY IS THIS MOVE SUPERHUMAN?</span>';
          alert("Error: " + err.message);
        });
    });
  }

  function renderMoveHistoryList(moves) {
    var container = document.getElementById("movesListContainer");
    if (!container) return;
    container.innerHTML = "";

    moves.forEach(function (m, idx) {
      var chip = document.createElement("button");
      chip.type = "button";
      chip.id = "moveChip_" + idx;
      chip.className = "move-chip";

      var dot = document.createElement("span");
      dot.className = "chip-dot dot-" + m.tag;

      var label = document.createElement("span");
      label.textContent = (m.turn === "white" ? m.move_num + "." : m.move_num + "...") + " " + m.san;

      chip.appendChild(dot);
      chip.appendChild(label);

      chip.addEventListener("click", function () {
        displayPly(idx);
      });

      container.appendChild(chip);
    });
  }

  // Keyboard Navigation for Chessboard
  window.addEventListener("keydown", function (e) {
    if (!boardModal || boardModal.hidden || !activeGameData) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (currentPlyIndex > 0) displayPly(currentPlyIndex - 1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (currentPlyIndex < activeGameData.moves.length - 1) displayPly(currentPlyIndex + 1);
    } else if (e.key === "Escape") {
      closeAnomalyBoard();
    }
  });

  if (btnFirst) btnFirst.addEventListener("click", function () { displayPly(0); });
  if (btnPrev) btnPrev.addEventListener("click", function () { if (currentPlyIndex > 0) displayPly(currentPlyIndex - 1); });
  if (btnNext) btnNext.addEventListener("click", function () {
    if (activeGameData && currentPlyIndex < activeGameData.moves.length - 1) displayPly(currentPlyIndex + 1);
  });
  if (btnLast) btnLast.addEventListener("click", function () {
    if (activeGameData) displayPly(activeGameData.moves.length - 1);
  });

  if (btnPlay) {
    btnPlay.addEventListener("click", function () {
      if (playTimer) {
        clearInterval(playTimer);
        playTimer = null;
        btnPlay.innerHTML = '<i class="bi bi-play-fill me-1"></i> <span>Play</span>';
      } else {
        btnPlay.innerHTML = '<i class="bi bi-pause-fill me-1"></i> <span>Pause</span>';
        playTimer = setInterval(function () {
          if (!activeGameData || currentPlyIndex >= activeGameData.moves.length - 1) {
            clearInterval(playTimer);
            playTimer = null;
            btnPlay.innerHTML = '<i class="bi bi-play-fill me-1"></i> <span>Play</span>';
            return;
          }
          displayPly(currentPlyIndex + 1);
        }, 1200);
      }
    });
  }

  // Auto-launch inspection if on dedicated inspect page or parameters given
  var autoUrl = (window.INSPECT_PAGE_DATA && window.INSPECT_PAGE_DATA.url) ||
                new URLSearchParams(window.location.search).get("url");
  var autoUser = (window.INSPECT_PAGE_DATA && window.INSPECT_PAGE_DATA.username) ||
                 new URLSearchParams(window.location.search).get("username");
  var autoOpp = (window.INSPECT_PAGE_DATA && window.INSPECT_PAGE_DATA.opponent) ||
                new URLSearchParams(window.location.search).get("opponent");

  if (autoUrl && autoUser) {
    openAnomalyBoard(autoUrl, autoUser, autoOpp);
  }

})();
