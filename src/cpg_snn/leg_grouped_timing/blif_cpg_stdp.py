"""
Learning a mutually-exclusive bursting CPG from a random start
===============================================================

Network
  N bursting units (BLIF). Each unit = a main LIF neuron + an isolated feedback (fb)
  LIF neuron that counts the main neuron's spikes and, on the 10th, sends one large
  inhibitory pulse back to ITS OWN main neuron. That ends the burst.
  Units talk to each other ONLY through inhibitory main -> main synapses W[post, pre].

Goal
  Bursts in strict round-robin order 0 -> 1 -> ... -> N-1 -> 0, 10 spikes each,
  never two units active at the same time.

Learning rule (causal-only inhibitory STDP, negative learning rate)
  d       = (post - pre) mod N          "how far pre is ahead of post in the target order"
  tau_d   = c * (d - 1) + tau1          small for the predecessor (d = 1), larger far away
  x_ij    : trace of pre j's spikes at synapse j -> i, decaying with tau_d
  on every post spike of i:  W_ij  <-  W_ij - eta * x_ij      (more inhibition)

  Only pre spikes that came BEFORE the post spike are in the trace, so post-before-pre
  pairs are ignored. The update stops by itself: once i fires long enough after j,
  exp(-dt / tau_d) is ~0 and W_ij no longer changes.

This file is written to be read, not to be fast or robust.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")            # headless: figures are saved, never shown
import matplotlib.pyplot as plt
import matplotlib.ticker

# Figure settings for npj Robotics (Nature Portfolio artwork rules)
plt.rcParams["svg.fonttype"] = "none"        # keep text as editable text, not outlines
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["font.size"] = 7                # all text is 7 pt
plt.rcParams["axes.labelsize"] = 7
plt.rcParams["xtick.labelsize"] = 7
plt.rcParams["ytick.labelsize"] = 7
plt.rcParams["axes.titlesize"] = 7
plt.rcParams["savefig.transparent"] = True   # no white box behind the plot
plt.rcParams["axes.linewidth"] = 0.5         # pt
plt.rcParams["xtick.major.width"] = 0.5
plt.rcParams["ytick.major.width"] = 0.5
plt.rcParams["xtick.major.size"] = 2.5
plt.rcParams["ytick.major.size"] = 2.5

MM = 1 / 25.4                                # mm -> inch (matplotlib sizes are in inches)
SINGLE_COLUMN = 88 * MM

# Neuron colors. Index 0 is neuron 1, index 1 is neuron 2, ...
#                 1 sky blue  2 orange   3 green    4 yellow   5 purple   6 indigo
CIRCLE_COLORS = ["#78C2EE", "#F2B441", "#5CC4A1", "#F4EB7A", "#D99BBF", "#9BA4E8"]
TRACE_COLORS  = ["#0072B2", "#E69F00", "#009E73", "#C7B400", "#CC79A7", "#332288"]


# ---------------------------------------------------------------------------
# 1. Your neuron classes (unchanged)
# ---------------------------------------------------------------------------
class LIFGeneralArray:
	def __init__(self,num_neurons,vth,du,dv,bias,u=0,v=0,ufloor=0,vfloor=0,refractory_period=0):
		self.vth = vth
		self.du = du
		self.dv = dv
		self.bias = bias
		self.u = np.ones(num_neurons)*u
		self.v = np.ones(num_neurons)*v
		self.ufloor = ufloor
		self.vfloor = vfloor
		self.refractory_period = refractory_period
		self.time_since_last_spike = np.zeros(num_neurons)
		self.num_neurons = num_neurons

	def next_step(self, current):
		self.u = self.u * (1 - self.du) + current
		self.v = self.v * (1 - self.dv) + self.u + self.bias

		refractory_mask = self.time_since_last_spike > 0
		self.v[refractory_mask] = 0
		self.time_since_last_spike = np.clip(self.time_since_last_spike - 1, 0, None)

		self.u = np.clip(self.u,self.ufloor,None)
		self.v = np.clip(self.v,self.vfloor,None)

		spike = self.v >= self.vth
		self.v[spike] = 0
		self.time_since_last_spike[spike] = self.refractory_period
		return spike.astype(np.float32)

	def reset(self, u=0, v=0):
		self.u.fill(u)
		self.v.fill(v)


# ---------------------------------------------------------------------------
# 2. The CPG: N BLIF units, coupled only by inhibitory main -> main synapses
# ---------------------------------------------------------------------------
class BLIFCPG:
	"""
	Same equations as N separate BurstingLIF objects, but the N main neurons share
	one LIFGeneralArray and the N fb neurons share another, so we can write the
	network input as a single matrix product W @ spikes.
	"""

	def __init__(self, W, i_app=16, spikes_per_burst=10):
		self.N = W.shape[0]
		self.W = W                                   # W[post, pre], all <= 0
		self.i_app = i_app                           # same constant drive to every unit
		vth = 100
		self.to_fb_weight = vth // spikes_per_burst  # fb fires on the 10th main spike
		self.from_fb_weight = -10000                 # fb -> own main only

		# main: du = 0.1, dv = 0.3, refractory 1 step
		self.main = LIFGeneralArray(self.N, vth, 0.1, 0.3, 0, ufloor=-vth * 100,
		                            vfloor=-vth * 100, refractory_period=1)
		# fb: du = 1, dv = 0 -> v_fb simply counts main spikes (no leak)
		self.fb = LIFGeneralArray(self.N, vth, 1.0, 0.0, 0, ufloor=-vth * 100,
		                          vfloor=-vth * 100, refractory_period=0)

	def reset(self, rng):
		"""Random starting state. Needed: identical states stay in lockstep forever."""
		self.main.reset(); self.fb.reset()
		self.main.time_since_last_spike[:] = 0
		self.fb.time_since_last_spike[:] = 0
		self.main.u = rng.uniform(-2000, 200, self.N)
		self.main.v = rng.uniform(-2000, 99, self.N)
		self.fb.v = rng.integers(0, 10, self.N) * float(self.to_fb_weight)   # partial burst counts
		self.main_spikes = np.zeros(self.N)          # last step's spikes (network input)
		self.fb_pulse = np.zeros(self.N)             # last step's fb -> main pulse

	def step(self):
		current = self.i_app + self.W @ self.main_spikes + self.fb_pulse
		self.main_spikes = self.main.next_step(current).astype(float)
		fb_spikes = self.fb.next_step(self.main_spikes * self.to_fb_weight)
		self.fb_pulse = fb_spikes * self.from_fb_weight
		return self.main_spikes


# ---------------------------------------------------------------------------
# 3. Target-order distance and the STDP time constants
# ---------------------------------------------------------------------------
def ring_distance(N):
	"""d[post, pre] = (post - pre) mod N.  d = 1: pre is post's predecessor."""
	idx = np.arange(N)
	return (idx[:, None] - idx[None, :]) % N


def stdp_time_constants(N, c, tau1):
	"""tau_d = c * (d - 1) + tau1 for every off-diagonal synapse; 0 on the diagonal."""
	d = ring_distance(N)
	return np.where(d > 0, c * (d - 1) + tau1, 0.0)


# ---------------------------------------------------------------------------
# 4. Training: one epoch = random start, run T steps, apply STDP online
# ---------------------------------------------------------------------------
def train(N, c, tau1=0.5, eta=2.0, epochs=60, T=3000, seed=0):
	rng = np.random.default_rng(seed)
	off_diag = ~np.eye(N, dtype=bool)

	# small random inhibitory weights to start
	W = np.where(off_diag, -rng.uniform(0, 10, (N, N)), 0.0)
	W_initial = W.copy()            # keep a copy: training changes W in place
	net = BLIFCPG(W)

	tau = stdp_time_constants(N, c, tau1)
	trace_decay = np.where(off_diag, np.exp(-1.0 / np.where(off_diag, tau, 1.0)), 0.0)

	update_per_epoch = []
	for epoch in range(epochs):
		net.reset(rng)
		trace = np.zeros((N, N))        # trace[post, pre]
		total_update = 0.0

		for t in range(T):
			spikes = net.step()

			# STDP: every unit that spiked now is a post neuron. The trace only holds
			# pre spikes from EARLIER steps (it is updated below), so this is causal only.
			for post in np.flatnonzero(spikes):
				update = eta * trace[post]
				net.W[post] -= update            # negative learning rate: more inhibition
				total_update += update.sum()

			# now add this step's spikes as new pre spikes
			trace = trace * trace_decay + spikes[None, :]
			trace[~off_diag] = 0

		update_per_epoch.append(total_update)
	return W_initial, net.W, np.array(update_per_epoch)


# ---------------------------------------------------------------------------
# 5. Evaluation: does a fixed W produce the target pattern from unseen states?
# ---------------------------------------------------------------------------
def find_bursts(spike_raster, max_isi=4):
	"""List of (unit, first_step, last_step, n_spikes), sorted by first_step."""
	bursts = []
	for unit, row in enumerate(spike_raster):
		times = np.flatnonzero(row)
		if len(times) == 0:
			continue
		breaks = np.flatnonzero(np.diff(times) > max_isi) + 1
		for b in np.split(times, breaks):
			bursts.append((unit, b[0], b[-1], len(b)))
	return sorted(bursts, key=lambda b: b[1])


def pattern_is_correct(spike_raster, spikes_per_burst=10):
	"""Exact spike count, strict round-robin order, no overlap. Edge bursts ignored."""
	N = spike_raster.shape[0]
	bursts = find_bursts(spike_raster)[1:-1]
	if len(bursts) < 2 * N:
		return False
	for (u0, s0, e0, n0), (u1, s1, e1, n1) in zip(bursts, bursts[1:]):
		if n0 != spikes_per_burst:      return False   # wrong burst length
		if u1 != (u0 + 1) % N:          return False   # wrong order
		if s1 <= e0:                    return False   # overlap
	return True


def run(W, seed, T):
	net = BLIFCPG(W.copy())
	net.reset(np.random.default_rng(seed))
	return np.array([net.step() for _ in range(T)]).T     # (N, T)


def held_out_success(W, n_states=10, T=5000):
	"""Fraction of unseen random starts that settle into the target pattern."""
	ok = [pattern_is_correct(run(W, 1000 + s, T)[:, T // 2:]) for s in range(n_states)]
	return sum(ok), n_states


# ---------------------------------------------------------------------------
# 6. Figures
# ---------------------------------------------------------------------------
def save_svg(fig, filename):
	"""Save as SVG with Arial as the only font name, so Illustrator finds the font."""
	fig.savefig(filename)

	with open(filename, "r", encoding="utf-8") as f:
		svg_text = f.read()

	# matplotlib writes the whole fallback list into every text element
	font_list = "'Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans', sans-serif"
	svg_text = svg_text.replace(font_list, "Arial")

	# write font and size as plain attributes instead of CSS, which is simpler to import
	svg_text = svg_text.replace('style="font-size: 7px; font-family: Arial; text-anchor: middle"',
	                            'font-family="Arial" font-size="7" text-anchor="middle"')
	svg_text = svg_text.replace('style="font-size: 7px; font-family: Arial; text-anchor: end"',
	                            'font-family="Arial" font-size="7" text-anchor="end"')
	svg_text = svg_text.replace('style="font-size: 7px; font-family: Arial; text-anchor: start"',
	                            'font-family="Arial" font-size="7" text-anchor="start"')
	svg_text = svg_text.replace('style="font-size: 7px; font-family: Arial"',
	                            'font-family="Arial" font-size="7"')

	with open(filename, "w", encoding="utf-8") as f:
		f.write(svg_text)


# Spike figure layout, in points (72 points = 1 inch).
# To change the size of the figure, change these numbers. Do not scale it in Illustrator,
# because that also scales the 7 pt text.
FIG_WIDTH = 88 * MM * 72
ROW_HEIGHT = 10.5          # one neuron row; the numbered circle is 9 pt
LEFT = 30                  # room for the circles and the "Neuron" label
RIGHT = 9
BOTTOM = 25                # room for the tick labels and "Time step"
TITLE = 13                 # room for the title above each panel
GAP = 7                    # space between the two panels


def draw_spikes(ax, raster, title, first_step, last_step):
	"""Draw one spike raster on ax, neuron 1 at the top."""
	N = raster.shape[0]

	for unit in range(N):
		spike_times = np.flatnonzero(raster[unit])
		in_window = (spike_times >= first_step) & (spike_times < last_step)
		spike_times = spike_times[in_window]
		ax.vlines(spike_times, unit - 0.4, unit + 0.4, color=TRACE_COLORS[unit], lw=0.6,
		          clip_on=False)       # no clip mask, so Illustrator does not warn

		# numbered circle to the left of the row
		# x is in axes units (0 = left edge), y is in data units (the row)
		label_position = ax.get_yaxis_transform()
		ax.plot(-0.04, unit, marker="o", markersize=9, markerfacecolor=CIRCLE_COLORS[unit],
		        markeredgecolor="none", transform=label_position, clip_on=False)
		ax.text(-0.04, unit, str(unit + 1), transform=label_position, color="black",
		        ha="center", va="center_baseline")

	ax.set_title(title, loc="left", pad=4)
	ax.set_xlim(first_step, last_step)
	ax.set_ylim(N - 0.5, -0.5)
	ax.set_yticks([])
	ax.set_xticks(np.arange(first_step, last_step + 1, (last_step - first_step) // 4))
	ax.set_ylabel("Neuron", labelpad=15)
	ax.spines["top"].set_visible(False)
	ax.spines["right"].set_visible(False)
	ax.spines["left"].set_visible(False)


def plot_spikes(raster, title, first_step, last_step, filename):
	"""One panel in its own file."""
	rows = raster.shape[0] * ROW_HEIGHT
	height = BOTTOM + rows + TITLE
	width = FIG_WIDTH

	fig = plt.figure(figsize=(width / 72, height / 72))
	ax = fig.add_axes([LEFT / width, BOTTOM / height, (width - LEFT - RIGHT) / width, rows / height])
	draw_spikes(ax, raster, title, first_step, last_step)
	ax.set_xlabel("Time step")

	save_svg(fig, filename)
	plt.close(fig)
	print("saved", filename)


def plot_before_after(raster_before, raster_after, first_step, last_step, filename):
	"""Before training on top, after training below, same time axis."""
	rows = raster_before.shape[0] * ROW_HEIGHT
	height = BOTTOM + rows + TITLE + GAP + rows + TITLE
	width = FIG_WIDTH
	ax_width = (width - LEFT - RIGHT) / width

	fig = plt.figure(figsize=(width / 72, height / 72))
	top_panel_y = BOTTOM + rows + TITLE + GAP
	ax_before = fig.add_axes([LEFT / width, top_panel_y / height, ax_width, rows / height])
	ax_after = fig.add_axes([LEFT / width, BOTTOM / height, ax_width, rows / height])

	draw_spikes(ax_before, raster_before, "Before training", first_step, last_step)
	draw_spikes(ax_after, raster_after, "After training", first_step, last_step)
	ax_before.set_xticklabels([])          # the time axis is labelled once, at the bottom
	ax_after.set_xlabel("Time step")

	save_svg(fig, filename)
	plt.close(fig)
	print("saved", filename)


def plot_weight_change(updates, filename):
	"""Total STDP weight change in each training epoch, log scale."""
	epochs = np.arange(1, len(updates) + 1)
	updates_to_plot = np.maximum(updates, 1e-3)      # a log axis cannot show 0

	fig, ax = plt.subplots(figsize=(SINGLE_COLUMN, 60 * MM))
	ax.semilogy(epochs, updates_to_plot, color="black", lw=1, clip_on=False)
	ax.set_xlim(0, len(updates))
	ax.set_xlabel("Training epoch")
	ax.set_ylabel("Total |\u0394W| per epoch")
	ax.spines["top"].set_visible(False)
	ax.spines["right"].set_visible(False)
	ax.minorticks_off()
	# plain numbers (0.1, 1, 10, ...): the small exponents in 10^x fall below the 5 pt limit
	ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))

	fig.subplots_adjust(left=0.15, right=0.97, bottom=0.16, top=0.96)
	save_svg(fig, filename)
	plt.close(fig)
	print("saved", filename)


# ---------------------------------------------------------------------------
# 7. Run it
# ---------------------------------------------------------------------------
if __name__ == "__main__":
	# Settings that worked in my tests:
	#   N = 2  : any c (only d = 1 exists, tau = tau1)
	#   N = 3  : c = 5   (c = 2 leaves a reversed-ring attractor in ~1/10 starts;
	#                     c >= 10 works but weights keep growing)
	#   N = 18 : c = 2   (updates die out; c = 5 also works but keeps drifting)
	N, c = 6, 2.0

	W_initial, W, updates = train(N, c, epochs=60, T=1500 if N <= 3 else 3000)
	ok, total = held_out_success(W)
	print(f"N = {N}, c = {c}: {ok}/{total} unseen random starts give the target pattern")
	print(f"weight change per epoch: first {updates[0]:.1f}, last {updates[-1]:.2f}")
	np.set_printoptions(precision=8, suppress=True, linewidth=200)
	print("learned W[post, pre]:\n", repr(W))

	# Run the network before and after training from the SAME unseen random start,
	# so the weights are the only difference between the two spike plots.
	raster_before = run(W_initial, seed=2024, T=800)
	raster_after = run(W, seed=2024, T=800)

	# steps 0 to 400: includes the settling period from the random start
	plot_spikes(raster_before, "Before training", 0, 400, f"blif_cpg_N{N}_spikes_before_training_400steps.svg")
	plot_spikes(raster_after, "After training", 0, 400, f"blif_cpg_N{N}_spikes_after_training_400steps.svg")
	plot_before_after(raster_before, raster_after, 0, 400, f"blif_cpg_N{N}_before_after_steps_0_400.svg")

	# steps 400 to 800: same runs, after settling
	plot_before_after(raster_before, raster_after, 400, 800, f"blif_cpg_N{N}_before_after_steps_400_800.svg")

	plot_weight_change(updates, f"blif_cpg_N{N}_stdp_weight_change.svg")