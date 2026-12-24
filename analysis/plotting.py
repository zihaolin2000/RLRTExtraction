# import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from pathlib import Path
# from .utilities import rt_quasi_deuteron
from .presets import *
from .christy_bodek_fit import calculate_cross_section_table

from matplotlib.backends.backend_pdf import PdfPages

# plot lists
EXP_QVPLOT_LIST = ['Yamaguchi', 'Barreau', 'Jourdan', 'Goldemberg', 'Buki', 'Photo-production']
EXP_Q2PLOT_LIST = ['Yamaguchi', 'Baran', 'Sheren', 'Photo-production']
THEORY_QVPLOT_LIST = ['SuSAv2 total', 'SuSAv2 qe', 'SuSAv2 qe+2p2h', 'EDRMF(QE)+SuSAv2(2p2h)', 'GFMC','ED-RMF', 'STA-QMC', 'CFG']
THEORY_Q2PLOT_LIST = ['SuSAv2 total', 'SuSAv2 qe', 'SuSAv2 qe+2p2h', 'EDRMF(QE)+SuSAv2(2p2h)', 'ED-RMF']
MC_QVPLOT_LIST = ['NuWro-SF', 'NuWro-SF-FSI', 'ACHILLES']
MC_Q2PLOT_LIST = ['NuWro-SF', 'NuWro-SF-FSI']

# scatter plotting styles
SCATTER_STYLES = {
    'Yamaguchi':{'color':'cyan', 's':10, 'marker':'o', 'edgecolors':'gray', 'linewidth':0.3, 'zorder':2},
    'Photo-production':{'s':30,'color':'lime','marker':'^','edgecolors':'gray','linewidth':0.5, 'zorder':2},
    'Goldemberg':{'color':'blue','marker':'d','s':15, 'edgecolors':'gray','linewidth':0.5, 'zorder':2},
    'Jourdan':{'color':'limegreen','marker':'v','s':15, 'edgecolors':'gray','linewidth':0.5, 'zorder':2},
    'Barreau':{'color':'yellow', 'marker':'H','s':15, 'edgecolors':'gray','linewidth':0.5, 'zorder':2},
    'Buki':{'color':'blue','marker':'P','s':15, 'edgecolors':'gray','linewidth':0.5, 'zorder':2},
    'Sheren':{'color':'deepskyblue','s':15, 'edgecolors':'gray','linewidth':0.5, 'zorder':2},
    'Baran':{'color':'orange','s':15, 'edgecolors':'gray','linewidth':0.5, 'zorder':2}
}

# error bar plotting styles
ERRORBAR_STYLES = {
    'Goldemberg':{'color':'skyblue','ecolor':'blue','markersize':0, 'capsize':0, 'lw':1, 'fmt':'D', 'elinewidth':1, 'alpha':0.5, 'zorder':1},
    'Yamaguchi':{'color':'gray','markersize':0, 'capsize':0, 'lw':0.5, 'elinewidth':1, 'alpha':0.5, 'zorder':1},
    'Jourdan':{'color':'limegreen','markersize':0, 'capsize':0, 'lw':1, 'fmt':'D', 'elinewidth':1, 'alpha':0.5, 'zorder':1},
    'Barreau':{'color':'black','markersize':0, 'capsize':0, 'lw':1, 'fmt':'D', 'elinewidth':1, 'alpha':0.5, 'zorder':1},
    'Buki':{'color':'blue','markersize':0, 'capsize':0, 'lw':1, 'fmt':'D', 'elinewidth':1, 'alpha':0.5, 'zorder':1},
    'Sheren':{'ecolor':'deepskyblue','markersize':0, 'capsize':0, 'lw':1, 'fmt':'D', 'elinewidth':1, 'alpha':0.5, 'zorder':1},
    'Baran':{'ecolor':'gray','markersize':0, 'capsize':0, 'lw':1, 'fmt':'D', 'elinewidth':1, 'alpha':0.5, 'zorder':1},
    'Photo-production':{'color':'lime','markersize':0, 'capsize':0, 'lw':1, 'fmt':'D', 'elinewidth':1, 'alpha':1, 'zorder':1}
}

# line plotting styles
LINE_STYLES = {
    'GFMC':{'color':'violet', 'linestyle':'solid','lw':2,'zorder':-1},
    'ED-RMF':{'color':'cornflowerblue', 'linestyle':'solid','lw':3, 'zorder':-1},
    'EDRMF(QE)+SuSAv2(2p2h)':{'color':'lime', 'linestyle':'solid','lw':1, 'zorder':-1},
    'CFG':{'color':'brown','linestyle':'-','lw':2, 'zorder':-1},
    'STA-QMC':{'color':'lime', 'linestyle':'solid','lw':2, 'zorder':-1},
    'SuSAv2 total':{'zorder':-1},
    'SuSAv2 qe':{'color':'violet', 'linestyle':'--','lw':2, 'zorder':-1},
    'SuSAv2 qe+2p2h':{'color':'violet', 'linestyle':'-','lw':2, 'zorder':-1},
    'NuWro-SF':{'color':'violet','lw':2,'linestyle':'-', 'zorder':-1},
    'NuWro-SF-FSI':{'color':'green','lw':2,'linestyle':'-', 'zorder':-1},
    'ACHILLES':{'color':'blue','linestyle':'dotted','lw':2.5, 'zorder':-1}
}

PLOT_LABELS = {
    'GFMC':'$R_L$, $R_T$ GFMC',
    'ED-RMF': '$R_L$(QE), $R_T$(QE) ED-RMF',
    'EDRMF(QE)+SuSAv2(2p2h)': '$R_L$, $R_T$ EDRMF(QE)+SuSAv2(2p2h)',
    'CFG': '$R_L$, $R_T$ Correlated-Fermi-Gas',
    'STA-QMC': '$R_L$, $R_T$ STA-QMC',
    'SuSAv2 total': '$R_L$, $R_T$ SuSAv2(total)',
    'SuSAv2 qe': '$R_L$, $R_T$ SuSAv2(QE)',
    'SuSAv2 qe+2p2h': '$R_L$, $R_T$ SuSAv2(QE+2p2h)',
    'NuWro-SF': '$R_L$(QE), $R_T$(QE) NuWro-SF',
    'NuWro-SF-FSI': '$R_L$(QE), $R_T$(QE) NuWro-SF-FSI',
    'ACHILLES':'$R_L$(QE), $R_T$(QE) ACHILLES',
    'Goldemberg':'$R_T$ Goldemberg',
    'Yamaguchi':'$R_L$, $R_T$ Yamaguchi',
    'Jourdan':'$R_L$, $R_T$ Jourdan',
    'Barreau':'$R_L$, $R_T$ Barreau',
    'Buki':'$R_L$, $R_T$ Buki',
    'Sheren':'$R_L$, $R_T$ Alsalmi:2025',
    'Baran':'$R_L$, $R_T$ Baran ($Q^2=0.1$ GeV$^2$/c$^2$)',
    'Photo-production':'$R_T$ Photo-production\n($Q^2=0$ GeV$^2$/c$^2$)'
}

# plot vertical dash lines at invariant mass w = 0.93, 1.07, 1.23 GeV/c^2
W_PLOT_LIST = [0.93, 1.07, 1.23]
W_PLOT_COLORS = {0.93:'darkorange', 1.07:'turquoise', 1.23:'slateblue'}

# plot hights
RLRT_QVPLOT_HEIGHTS = {
    0.1:[80.0,12],
    0.148:[90.0,27],
    0.167:[80.0,30],
    0.205:[80.0,35],
    0.24:[60.0,41],
    0.3:[50.0,44],
    0.38:[30.0,35],
    0.475:[17.5,45],
    0.57:[10.0,35],
    0.649:[10.0,32],
    0.756:[6.0,35],
    0.991:[10.0,40],
    1.619:[65.0,45],
    1.921:[120.0,50],
    2.213:[80.0,60],
    2.5:[50.0,26],
    2.783:[40.0,15],
    3.5:[12.5,12]
}

RLRT_QVINSET_HEIGHTS = {
    1.619:[0.6, 2.5],
    1.921:[0.3, 1.3],
    2.213:[0.15, 0.8],
    2.5:[0.1, 0.5],
    2.783:[0.06, 0.3],
    3.5:[0.013, 0.07]
}

RLRT_QVINSET_XLIMS = {
    1.619:[0.86, 1.23],
    1.921:[1.10, 1.50],
    2.213:[1.34, 1.78],
    2.5:[1.58, 2.06],
    2.783:[1.82, 2.34],
    3.5:[2.44, 3.08]
}

RLRT_Q2PLOT_HEIGHTS = {
    0.01:[80,20],
    0.02:[65,33],
    0.026:[80,35],
    0.04:[70,35],
    0.056:[60,41],
    0.093:[40,40],
    0.12:[32,35],
    0.16:[22,30],
    0.265:[100,30],
    0.38:[60,25],
    0.5:[50,25],
    0.8:[30,20],
    1.25:[15,15],
    1.75:[12,9],
    2.25:[8,8],
    2.75:[4,6],
    3.25:[3,4],
    3.75:[2,3]
}

RLRT_Q2INSET_HEIGHTS = {
    0.01:[20.0,13.0],
    0.02:[30.0,27.0],
    0.026:[40.0,30.0],
    0.04:[500.0,35.0],
    0.056:[500.0,41.0],
    0.093:[20.0,44.0],
    0.12:[20.0,45.0],
    0.16:[80.0,45.0],
    0.265:[11.0,49.0],
    0.38:[6.0,30.0],
    0.5:[5.0,30.0],
    0.8:[2.0,15.0],
    1.25:[0.6,5.0],
    1.75:[0.2,3.0],
    2.25:[0.2,2.0],
    2.75:[0.05,1.0],
    3.25:[0.03,0.7],
    3.75:[0.02,0.22]
}

RLRT_Q2INSET_XLIMS = {
    0.265:[0,0.7],
    0.38:[0.1,0.67],
    0.5:[0.05,0.8],
    0.8:[0.2,0.9],
    1.25:[0.4,1.2],
    1.75:[0.7,1.5],
    2.25:[0.9,1.8],
    2.75:[1.2,2.0],
    3.25:[1.4,2.4],
    3.75:[1.7,2.7]
}

def apply_jourdan_corrections(df_this_analysis: pd.DataFrame, bin_column: str) -> pd.DataFrame:
    """Return extracted responses and errors scaled in the low-kinematics bins."""
    cutoff = {'qvcenter': 0.9, 'q2center': 0.8}[bin_column]
    low_bins = df_this_analysis[bin_column] < cutoff
    rl_factor = np.where(low_bins, RL_CORRECTION, 1.0)
    rt_factor = np.where(low_bins, RT_CORRECTION, 1.0)
    return df_this_analysis.assign(
        rl=df_this_analysis['rl'] * rl_factor,
        rlerr=df_this_analysis['rlerr'] * rl_factor,
        rt=df_this_analysis['rt'] * rt_factor,
        rterr=df_this_analysis['rterr'] * rt_factor,
    )


def plot_response_qvbin(df_this_analysis : pd.DataFrame, qvcenters : list[float] = [0.3, 0.38, 0.57], 
        figsize_per_row : tuple[float, float] = (11, 1.8), bbox_to_anchor=(0.5, -0.02),
        sharex : bool = False, figshow : bool = False, theory_plot_list : list[str] = THEORY_QVPLOT_LIST, sheet_CBfit : pd.DataFrame = None,
        exp_plot_list : list[str] = EXP_QVPLOT_LIST, mc_plot_list : list[str] = MC_QVPLOT_LIST) -> Figure:
    # Work with corrected plotting values without modifying the original extraction.
    df_this_analysis = apply_jourdan_corrections(df_this_analysis, 'qvcenter')

    fig, axs = plt.subplots(nrows=len(qvcenters), ncols=2, figsize=(figsize_per_row[0], figsize_per_row[1] * len(qvcenters) + 1.5), dpi=200, sharex=sharex, squeeze=False)
    handles = []
    labels = []

    repo_path = Path(__file__).resolve().parent.parent
    plot_xlsx = repo_path/'Carbon/one_sheet_to_rule_them_all.xlsx'
    if sheet_CBfit is None:
        sheet_CBfit = pd.read_excel(plot_xlsx, sheet_name='CBfit_qvbin')
    sheet_mc_rl = pd.read_excel(plot_xlsx, sheet_name='mc_rl_qvbin')
    sheet_mc_rt = pd.read_excel(plot_xlsx, sheet_name='mc_rt_qvbin')
    sheet_exp_rl = pd.read_excel(plot_xlsx, sheet_name='exp_rl_qvbin')
    sheet_exp_rt = pd.read_excel(plot_xlsx, sheet_name='exp_rt_qvbin')
    sheet_theory_rl = pd.read_excel(plot_xlsx, sheet_name='theory_rl_qvbin')
    sheet_theory_rt = pd.read_excel(plot_xlsx, sheet_name='theory_rt_qvbin')

    # helper function to plot on given axes
    def plot_on_rlrt_subplots(ax_rl, ax_rt, qvcenter):
        # plot vertical dash lines at w = 0.93, 1.07, 1.23 GeV/c^2
        for w in W_PLOT_LIST:
            nu_w = 0.025 - MASS_NUCLEON + np.sqrt(qvcenter**2 + w**2)
            if nu_w < qvcenter:
                ax_rl.axvline(x = nu_w, color = W_PLOT_COLORS[w], linestyle = 'dashdot', lw = 1, label = f'$W={w}$ GeV/c$^2$', zorder=-2)
                ax_rt.axvline(x = nu_w, color = W_PLOT_COLORS[w], linestyle = 'dashdot', lw = 1, zorder=-2)

        # plot q2 = 0 vertical dash line
        ax_rl.axvline(x=qvcenter, color = 'brown', linestyle='dashdot',lw=1,label=f'$Q^2$ = 0 GeV$^2$/c$^2$', zorder=-2)
        ax_rt.axvline(x=qvcenter, color = 'brown', linestyle='dashdot',lw=1, zorder=-2)

        # plot Christy Bodek fit
        ChristyBodekFit = sheet_CBfit.loc[sheet_CBfit['qv']==qvcenter].copy()
        ax_rl.plot(ChristyBodekFit['nu'],ChristyBodekFit["rltot"],color='black',label="$R_L$(total), $R_T$(total) Christy-Bodek-2026", linestyle='solid',lw=0.8, zorder=0)
        ax_rt.plot(ChristyBodekFit['nu'],ChristyBodekFit["rttot"], color='black', linestyle='solid',lw=0.8, zorder=0)
        ax_rl.plot(ChristyBodekFit['nu'],ChristyBodekFit["rlqe"], color='black',label="$R_L$(QE), $R_T$(QE+TE) Christy-Bodek-2026", linestyle='dotted',lw=0.8, zorder=0)
        ax_rt.plot(ChristyBodekFit['nu'],ChristyBodekFit["rtqe"] + ChristyBodekFit["rte"], color='black', linestyle='dotted',lw=0.8, zorder=0)

        # plot mc as lines
        for mc in mc_plot_list:
            df_rl = sheet_mc_rl.loc[(sheet_mc_rl['qv']==qvcenter) & (sheet_mc_rl['mc']==mc)]
            df_rt = sheet_mc_rt.loc[(sheet_mc_rt['qv']==qvcenter) & (sheet_mc_rt['mc']==mc)]
            if len(df_rl) > 0:
                ax_rl.plot(df_rl['nu'], df_rl['rl'], **LINE_STYLES[mc], label=PLOT_LABELS[mc])
            if len(df_rt) > 0:
                ax_rt.plot(df_rt['nu'], df_rt['rt'], **LINE_STYLES[mc])

        # plot theory as lines
        for theory in theory_plot_list:
            if theory.startswith('SuSAv2'):
                df_rl = sheet_theory_rl.loc[(sheet_theory_rl['qv']==qvcenter) & (sheet_theory_rl['theory']=='SuSAv2')]
                if len(df_rl) > 0:
                    if theory.endswith('qe'):
                        ax_rl.plot(df_rl['nu'], df_rl['rlqe'], **LINE_STYLES[theory], label=PLOT_LABELS[theory])
                    elif theory.endswith('qe+2p2h'):
                        ax_rl.plot(df_rl['nu'], df_rl['rlqe']+df_rl['rl2p2h'], **LINE_STYLES[theory], label=PLOT_LABELS[theory])
                    elif theory.endswith('total'):
                        ax_rl.plot(df_rl['nu'], df_rl['rl'], **LINE_STYLES[theory], label=PLOT_LABELS[theory])
            else:
                df_rl = sheet_theory_rl.loc[(sheet_theory_rl['qv']==qvcenter) & (sheet_theory_rl['theory']==theory)]
                if len(df_rl) > 0:
                    ax_rl.plot(df_rl['nu'], df_rl['rl'], **LINE_STYLES[theory], label=PLOT_LABELS[theory])

            if theory.startswith('SuSAv2'):
                df_rt = sheet_theory_rt.loc[(sheet_theory_rt['qv']==qvcenter) & (sheet_theory_rt['theory']=='SuSAv2')]
                if len(df_rt) > 0:
                    if theory.endswith('qe'):
                        ax_rt.plot(df_rt['nu'], df_rt['rtqe'], **LINE_STYLES[theory])
                    elif theory.endswith('qe+2p2h'):
                        ax_rt.plot(df_rt['nu'], df_rt['rtqe']+df_rt['rt2p2h'], **LINE_STYLES[theory])
                    elif theory.endswith('total'):
                        ax_rl.plot(df_rt['nu'], df_rt['rt'], **LINE_STYLES[theory])
            else:
                df_rt = sheet_theory_rt.loc[(sheet_theory_rt['qv']==qvcenter) & (sheet_theory_rt['theory']==theory)]
                if len(df_rt) > 0:
                    ax_rt.plot(df_rt['nu'], df_rt['rt'], **LINE_STYLES[theory])
     
        # plot experiment data as scatter and error bars
        for exp in exp_plot_list:
            df_rl = sheet_exp_rl.loc[(sheet_exp_rl['qv']==qvcenter) & (sheet_exp_rl['experiment']==exp)]
            df_rt = sheet_exp_rt.loc[(sheet_exp_rt['qv']==qvcenter) & (sheet_exp_rt['experiment']==exp)]
            if len(df_rl) > 0:
                ax_rl.errorbar(df_rl['nu'], df_rl['rl'], yerr=df_rl['rlerr'], **ERRORBAR_STYLES[exp])
                ax_rl.scatter(df_rl['nu'], df_rl['rl'], **SCATTER_STYLES[exp])
            if len(df_rt) > 0:
                ax_rt.errorbar(df_rt['nu'], df_rt['rt'], yerr=df_rt['rterr'], **ERRORBAR_STYLES[exp])
                ax_rt.scatter(df_rt['nu'], df_rt['rt'], **SCATTER_STYLES[exp], label=PLOT_LABELS[exp])

        # plot this analysis
        df_qvbin = df_this_analysis.loc[df_this_analysis['qvcenter'] == qvcenter]
        if qvcenter > 0.1 and qvcenter <= 0.475:
            df_qvbin = df_qvbin.loc[df_qvbin['ex']>=0.03]
        if qvcenter in [0.148,0.167,0.205,0.24,0.3]:
            # avoid overlapping with Yamaguchi
            nu_yam = sheet_exp_rl.loc[(sheet_exp_rl['qv']==qvcenter) & (sheet_exp_rl['experiment']=='Yamaguchi')]['nu'].max()
            df_qvbin = df_qvbin.loc[df_qvbin['nu'] >= nu_yam]
        ax_rl.errorbar(df_qvbin['nu'], df_qvbin['rl'], yerr = df_qvbin['rlerr'], ecolor='red', markersize=0, capsize=0, lw=1, fmt='D', elinewidth=1, alpha=0.5, zorder=2) 
        ax_rl.scatter(df_qvbin['nu'], df_qvbin['rl'], color='red', label = '$R_L$, $R_T$ this analysis', marker='D', s=15, edgecolors='gray', linewidth=0.5, zorder=2)
        ax_rt.errorbar(df_qvbin['nu'], df_qvbin['rt'], yerr = df_qvbin['rterr'], ecolor='red', markersize=0, capsize=0, lw=1, fmt='D', elinewidth=1, alpha=0.5, zorder=2)
        ax_rt.scatter(df_qvbin['nu'], df_qvbin['rt'], color='red', marker='D', s=15, edgecolors='gray', linewidth=0.5, zorder=2)

    # loop over given qv centers
    for i, qvcenter in enumerate(qvcenters):
        if qvcenter not in QVCENTERS:
            print(f'q={qvcenter} not in spreadsheet')
            continue

        plot_on_rlrt_subplots(axs[i, 0], axs[i, 1], qvcenter)

        # handle legend labels
        h, l = axs[i, 0].get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)
        h, l = axs[i, 1].get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)

        # main axs styling
        axs[i, 0].text(0.95, 0.95,'$R_L$ ($|\mathbf{q}|$ = '+f'{qvcenter} GeV/c)',transform=axs[i, 0].transAxes,ha='right',va='top',color='gray')
        axs[i, 0].tick_params(which='both', direction='in', top=True, right=True)
        axs[i, 0].minorticks_on()
        axs[i, 0].set_ylabel(r'$R_L$ (GeV$^{-1}$)')
        axs[i, 0].set_xlim(0, qvcenter*1.05)
        # set RL y lower lim to contain negative points:
        df_qvbin = df_this_analysis.loc[df_this_analysis['qvcenter'] == qvcenter]
        df_qvbin = df_qvbin.loc[df_qvbin['nu']>=0.03]
        if qvcenter < 0.991:
            axs[i, 0].set_ylim(
                0 if df_qvbin['rl'].min()>=0 else df_qvbin['rl'].min() - 0.05*(df_qvbin['rl'].max()-df_qvbin['rl'].min()), 
                RLRT_QVPLOT_HEIGHTS[qvcenter][0])
        elif qvcenter == 0.991:
            axs[i, 0].set_ylim(0, RLRT_QVPLOT_HEIGHTS[qvcenter][0])

        axs[i, 1].text(0.95, 0.95,'$R_T$ ($|\mathbf{q}|$ = '+f'{qvcenter} GeV/c)',transform=axs[i, 1].transAxes,ha='right',va='top',color='gray')
        axs[i, 1].tick_params(which='both', direction='in', top=True, right=True)
        axs[i, 1].minorticks_on()
        axs[i, 1].set_ylabel(r'$R_T$ (GeV$^{-1}$)')
        axs[i, 1].set_xlim(0, qvcenter*1.05)
        axs[i, 1].set_ylim(0, RLRT_QVPLOT_HEIGHTS[qvcenter][1])

        # add a horizontal line at y=0
        axs[i,0].axhline(y=0, color='gray', alpha=0.5, lw=0.7)
        axs[i,1].axhline(y=0, color='gray', alpha=0.5, lw=0.7)

        # # plot at a ylim that covers rl, also put a text showing nu location
        # df_qvbin = df_this_analysis.loc[df_this_analysis['qvcenter'] == qvcenter]
        # y_range = df_qvbin['rl'].max()-df_qvbin['rl'].min()
        # axs[i, 0].set_ylim(df_qvbin['rl'].min()-y_range*0.05, df_qvbin['rl'].max()+y_range*0.05)
        # for index, row in df_qvbin.iterrows():
        #     row_nu = row['nu']
        #     axs[i, 0].text(row['nu'], row['rl'], f'nu={round(row_nu,3)}', fontsize=3)
        # y_range = df_qvbin['rt'].max()-df_qvbin['rt'].min()
        # axs[i, 1].set_ylim(df_qvbin['rt'].min()-y_range*0.05, df_qvbin['rt'].max()+y_range*0.05)

         # put inset plot at top left corner
        if qvcenter >= 1.619:
            ax_inset0 = inset_axes(axs[i, 0], width="55%", height="50%", loc='upper left')
            ax_inset1 = inset_axes(axs[i, 1], width="55%", height="50%", loc='upper left')

            # plot on inset plot
            plot_on_rlrt_subplots(ax_inset0, ax_inset1, qvcenter)

            # inset axs styling
            # ax_inset0.set_xlim(RLRT_QVINSET_XLIMS[qvcenter][0], RLRT_QVINSET_XLIMS[qvcenter][1])
            # ax_inset0.set_ylim(0, RLRT_QVINSET_HEIGHTS[qvcenter][0])
            # ax_inset1.set_xlim(RLRT_QVINSET_XLIMS[qvcenter][0], RLRT_QVINSET_XLIMS[qvcenter][1])
            # ax_inset1.set_ylim(0, RLRT_QVINSET_HEIGHTS[qvcenter][1])
            nu_lowW = 0.025 - MASS_NUCLEON + np.sqrt(qvcenter**2 + 0.93**2)
            nu_highW = 0.025 - MASS_NUCLEON + np.sqrt(qvcenter**2 + 1.23**2)
            nu_rangeW = nu_highW - nu_lowW
            ax_inset0.set_xlim(nu_lowW - 1.5*nu_rangeW, nu_highW + 1.5*nu_rangeW)
            ax_inset1.set_xlim(nu_lowW - 1.5*nu_rangeW, nu_highW + 1.5*nu_rangeW)
            ChristyBodekFit = sheet_CBfit.loc[sheet_CBfit['qv']==qvcenter].copy()
            ax_inset0.set_ylim(0, ChristyBodekFit['rlqe'].max()*2)
            ax_inset1.set_ylim(0, ChristyBodekFit['rtqe'].max()*2)

            ax_inset0.yaxis.tick_right()
            ax_inset0.tick_params(which='both', direction='in', top=True, right=True)
            ax_inset0.minorticks_on()
            ax_inset1.yaxis.tick_right()
            ax_inset1.tick_params(which='both', direction='in', top=True, right=True)
            ax_inset1.minorticks_on()

            # set master axs range
            df_qvbin = df_this_analysis.loc[df_this_analysis['qvcenter'] == qvcenter]
            xrange = df_qvbin['nu'].max() - df_qvbin['nu'].min()
            axs[i, 0].set_xlim(df_qvbin['nu'].min() - xrange*0.2, qvcenter + xrange*0.06)
            axs[i, 1].set_xlim(df_qvbin['nu'].min() - xrange*0.2, qvcenter + xrange*0.06)
            axs[i, 0].set_ylim(0, (df_qvbin['rl']+df_qvbin['rlerr']).max()*1.05)

            df_photon = sheet_exp_rt.loc[(sheet_exp_rt['qv']==qvcenter) & (sheet_exp_rt['experiment']=='Photo-production')]
            axs[i, 1].set_ylim(0, np.max([
                df_qvbin['rt'].max()*1.05,
                df_photon['rt'].max()*1.05
            ]))

    # add x-axis label only to the last subplot
    axs[-1, 0].set_xlabel(r'$\nu$ (GeV)')
    axs[-1, 1].set_xlabel(r'$\nu$ (GeV)')

    # find unique legend labels, put it at bottom
    unique = dict(zip(labels, handles))
    handles = list(unique.values())
    labels = list(unique.keys())
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=bbox_to_anchor, frameon=False)
    # fig.tight_layout()
    if figshow:
        plt.show()
    plt.close()

    return fig

def plot_response_q2bin(df_this_analysis : pd.DataFrame, q2centers : list[float] = [0.093, 0.12, 0.16],
        figsize_per_row : tuple[float, float] = (11, 1.8), bbox_to_anchor=(0.5, -0.02),
        sharex : bool = False, figshow : bool = False, theory_plot_list : list[str] = THEORY_Q2PLOT_LIST, sheet_CBfit : pd.DataFrame = None,
        exp_plot_list : list[str] = EXP_Q2PLOT_LIST, mc_plot_list : list[str] = MC_Q2PLOT_LIST) -> Figure:
    # Work with corrected plotting values without modifying the original extraction.
    df_this_analysis = apply_jourdan_corrections(df_this_analysis, 'q2center')

    fig, axs = plt.subplots(nrows=len(q2centers), ncols=2, figsize=(figsize_per_row[0], figsize_per_row[1] * len(q2centers) + 1.5), dpi=200, sharex=sharex, squeeze=False)
    handles = []
    labels = []

    repo_path = Path(__file__).resolve().parent.parent
    plot_xlsx = repo_path/'Carbon/one_sheet_to_rule_them_all.xlsx'
    if sheet_CBfit is None:
        sheet_CBfit = pd.read_excel(plot_xlsx, sheet_name='CBfit_q2bin')
    sheet_mc_rl = pd.read_excel(plot_xlsx, sheet_name='mc_rl_q2bin')
    sheet_mc_rt = pd.read_excel(plot_xlsx, sheet_name='mc_rt_q2bin')
    sheet_exp_rl = pd.read_excel(plot_xlsx, sheet_name='exp_rl_q2bin')
    sheet_exp_rt = pd.read_excel(plot_xlsx, sheet_name='exp_rt_q2bin')
    sheet_theory_rl = pd.read_excel(plot_xlsx, sheet_name='theory_rl_q2bin')
    sheet_theory_rt = pd.read_excel(plot_xlsx, sheet_name='theory_rt_q2bin')

    # helper function to plot on given axes
    def plot_on_rl_subplots(ax_rl, q2center):
        # plot vertical dash lines at w = 0.93, 1.07, 1.23 GeV/c^2
        for w in W_PLOT_LIST:
            nu_w = 0.025 + (w**2 + q2center - MASS_NUCLEON**2)/(2 * MASS_NUCLEON)
            ax_rl.axvline(x = nu_w, color = W_PLOT_COLORS[w], linestyle = 'dashdot', lw = 1, label = f'$W={w}$ GeV/c$^2$', zorder=-2)
        nu_wmax = 0.025 + (W_PLOT_LIST[2]**2 + q2center - MASS_NUCLEON**2)/(2 * MASS_NUCLEON)

        # plot Christy Bodek fit
        ChristyBodekFit = sheet_CBfit.loc[sheet_CBfit['q2']==q2center].copy()
        ax_rl.plot(ChristyBodekFit['nu'],ChristyBodekFit["rltot"],color='black',label="$R_L$(total), $R_T$(total) Christy-Bodek-2026", linestyle='solid',lw=0.8, zorder=0)
        ax_rl.plot(ChristyBodekFit['nu'],ChristyBodekFit["rlqe"], color='black',label="$R_L$(QE), $R_T$(QE+TE) Christy-Bodek-2026", linestyle='dotted',lw=0.8, zorder=0)

        # plot mc as lines
        for mc in mc_plot_list:
            df_rl = sheet_mc_rl.loc[(sheet_mc_rl['q2']==q2center) & (sheet_mc_rl['mc']==mc)]
            if len(df_rl) > 0:
                ax_rl.plot(df_rl['nu'], df_rl['rl'], **LINE_STYLES[mc], label=PLOT_LABELS[mc])

        # plot theory as lines
        for theory in theory_plot_list:
            if theory.startswith('SuSAv2'):
                df_rl = sheet_theory_rl.loc[(sheet_theory_rl['q2']==q2center) & (sheet_theory_rl['theory']=='SuSAv2')]
                if len(df_rl) > 0:
                    if theory.endswith('qe'):
                        ax_rl.plot(df_rl['nu'], df_rl['rlqe'], **LINE_STYLES[theory], label=PLOT_LABELS[theory])
                    elif theory.endswith('qe+2p2h'):
                        ax_rl.plot(df_rl['nu'], df_rl['rlqe']+df_rl['rl2p2h'], **LINE_STYLES[theory], label=PLOT_LABELS[theory])
                    elif theory.endswith('total'):
                        ax_rl.plot(df_rl['nu'], df_rl['rl'], **LINE_STYLES[theory], label=PLOT_LABELS[theory])
            else:
                df_rl = sheet_theory_rl.loc[(sheet_theory_rl['q2']==q2center) & (sheet_theory_rl['theory']==theory)]
                if len(df_rl) > 0:
                    ax_rl.plot(df_rl['nu'], df_rl['rl'], **LINE_STYLES[theory], label=PLOT_LABELS[theory])
        
        # plot experiment data as scatter and error bars
        for exp in exp_plot_list:
            df_rl = sheet_exp_rl.loc[(sheet_exp_rl['q2']==q2center) & (sheet_exp_rl['experiment']==exp)]
            if len(df_rl) > 0:
                ax_rl.errorbar(df_rl['nu'], df_rl['rl'], yerr=df_rl['rlerr'], **ERRORBAR_STYLES[exp])
                ax_rl.scatter(df_rl['nu'], df_rl['rl'], **SCATTER_STYLES[exp])

        # plot this analysis
        df_q2bin = df_this_analysis.loc[df_this_analysis['q2center'] == q2center]
        if q2center > 0.01 and q2center <= 0.16:
            df_q2bin = df_q2bin.loc[df_q2bin['ex']>=0.03]
        if q2center in [0.020, 0.026, 0.040, 0.056, 0.093]:
            # avoid overlapping with Yamaguchi
            nu_yam = sheet_exp_rl.loc[(sheet_exp_rl['q2']==q2center) & (sheet_exp_rl['experiment']=='Yamaguchi')]['nu'].max()
            df_q2bin = df_q2bin.loc[df_q2bin['nu'] >= nu_yam]
        ax_rl.errorbar(df_q2bin['nu'], df_q2bin['rl'], yerr = df_q2bin['rlerr'], ecolor='red', markersize=0, capsize=0, lw=1, fmt='D', elinewidth=1, alpha=0.5, zorder=2) 
        ax_rl.scatter(df_q2bin['nu'], df_q2bin['rl'], color='red', label = '$R_L$, $R_T$ this analysis', marker='D', s=15, edgecolors='gray', linewidth=0.5, zorder=2)
        if len(df_q2bin) > 0 and df_q2bin['nu'].max() > nu_wmax:
            xmax = df_q2bin['nu'].max()*1.1
        else:
            xmax = nu_wmax * 1.1
        axs[i, 0].set_xlim(0, xmax)
        

    # helper function to plot on given axes
    def plot_on_rt_subplots(ax_rt, q2center):
        # plot vertical dash lines at w = 0.93, 1.07, 1.23 GeV/c^2
        for w in W_PLOT_LIST:
            nu_w = 0.025 + (w**2 + q2center - MASS_NUCLEON**2)/(2 * MASS_NUCLEON)
            ax_rt.axvline(x = nu_w, color = W_PLOT_COLORS[w], linestyle = 'dashdot', lw = 1, zorder=-2)
        nu_wmax = 0.025 + (W_PLOT_LIST[2]**2 + q2center - MASS_NUCLEON**2)/(2 * MASS_NUCLEON)

        # plot Christy Bodek fit
        ChristyBodekFit = sheet_CBfit.loc[sheet_CBfit['q2']==q2center].copy()
        ax_rt.plot(ChristyBodekFit['nu'],ChristyBodekFit["rttot"], color='black', linestyle='solid',lw=0.8, zorder=0)
        ax_rt.plot(ChristyBodekFit['nu'],ChristyBodekFit["rtqe"] + ChristyBodekFit["rte"], color='black', linestyle='dotted',lw=0.8, zorder=0)

        # plot mc as lines
        for mc in mc_plot_list:
            df_rt = sheet_mc_rt.loc[(sheet_mc_rt['q2']==q2center) & (sheet_mc_rt['mc']==mc)]
            if len(df_rt) > 0:
                ax_rt.plot(df_rt['nu'], df_rt['rt'], **LINE_STYLES[mc])

        # plot theory as lines
        for theory in theory_plot_list:
            if theory.startswith('SuSAv2'):
                df_rt = sheet_theory_rt.loc[(sheet_theory_rt['theory']=='SuSAv2') & (sheet_theory_rt['q2']==q2center)]
                if len(df_rt) > 0:
                    if theory.endswith('qe'):
                        ax_rt.plot(df_rt['nu'], df_rt['rtqe'], **LINE_STYLES[theory])
                    elif theory.endswith('qe+2p2h'):
                        ax_rt.plot(df_rt['nu'], df_rt['rtqe']+df_rt['rt2p2h'], **LINE_STYLES[theory])
                    elif theory.endswith('total'):
                        ax_rt.plot(df_rt['nu'], df_rt['rt'], **LINE_STYLES[theory])
            else:
                df_rt = sheet_theory_rt.loc[(sheet_theory_rt['q2']==q2center) & (sheet_theory_rt['theory']==theory)]
                if len(df_rt) > 0:
                    ax_rt.plot(df_rt['nu'], df_rt['rt'], **LINE_STYLES[theory])
        
        # plot experiment data as scatter and error bars
        for exp in exp_plot_list:
            df_rt = sheet_exp_rt.loc[(sheet_exp_rt['q2']==q2center) & (sheet_exp_rt['experiment']==exp)]
            if len(df_rt) > 0:
                if exp == 'Photo-production':
                    ax_rt.plot(df_rt['nu'], df_rt['rt'], color='gray', lw=0.5, alpha=0.5)
                ax_rt.errorbar(df_rt['nu'], df_rt['rt'], yerr=df_rt['rterr'], **ERRORBAR_STYLES[exp])
                ax_rt.scatter(df_rt['nu'], df_rt['rt'], **SCATTER_STYLES[exp], label=PLOT_LABELS[exp])

        # plot this analysis
        df_q2bin = df_this_analysis.loc[df_this_analysis['q2center'] == q2center]
        if q2center > 0.01 and q2center <= 0.16:
            df_q2bin = df_q2bin.loc[df_q2bin['ex']>=0.03]
        if q2center in [0.02, 0.026, 0.04, 0.056, 0.093]:
            # avoid overlapping with Yamaguchi
            nu_yam = sheet_exp_rt.loc[(sheet_exp_rt['q2']==q2center) & (sheet_exp_rt['experiment']=='Yamaguchi')]['nu'].max()
            df_q2bin = df_q2bin.loc[df_q2bin['nu'] >= nu_yam]
        ax_rt.errorbar(df_q2bin['nu'], df_q2bin['rt'], yerr = df_q2bin['rterr'], ecolor='red', markersize=0, capsize=0, lw=1, fmt='D', elinewidth=1, alpha=0.5, zorder=2)
        ax_rt.scatter(df_q2bin['nu'], df_q2bin['rt'], color='red', marker='D', s=15, edgecolors='gray', linewidth=0.5, zorder=2)
        if len(df_q2bin) > 0 and df_q2bin['nu'].max() > nu_wmax:
            xmax = df_q2bin['nu'].max()*1.1
        else:
            xmax = nu_wmax * 1.1
        axs[i, 1].set_xlim(0, xmax)


    # loop over given q2 centers
    for i, q2center in enumerate(q2centers):
        if q2center not in Q2CENTERS:
            print(f'q2={q2center} not in spreadsheet')
            continue

        plot_on_rl_subplots(axs[i, 0], q2center)
        plot_on_rt_subplots(axs[i, 1], q2center)

        # handle legend labels
        h, l = axs[i, 0].get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)
        h, l = axs[i, 1].get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)

        # main axs styling
        axs[i, 0].text(0.95, 0.95,'$R_L$ ($Q^2$ = '+f'{q2center} GeV$^2$/c$^2$)',transform=axs[i, 0].transAxes,ha='right',va='top',color='gray')
        axs[i, 0].tick_params(which='both', direction='in', top=True, right=True)
        axs[i, 0].minorticks_on()
        axs[i, 0].set_ylabel(r'$R_L$ (GeV$^{-1}$)')
        # set RL y lower lim to contain negative points:
        df_q2bin = df_this_analysis.loc[df_this_analysis['q2center'] == q2center]
        df_q2bin = df_q2bin.loc[df_q2bin['nu']>=0.03]
        if q2center < 0.256:
            if q2center == 0.093:
                axs[i,0].set_ylim(-8, RLRT_Q2PLOT_HEIGHTS[q2center][0])
            else:
                axs[i, 0].set_ylim(
                    0 if df_q2bin['rl'].min()>=0 else df_q2bin['rl'].min() - 0.05*(df_q2bin['rl'].max()-df_q2bin['rl'].min()), 
                    RLRT_Q2PLOT_HEIGHTS[q2center][0])
        else:
            axs[i, 0].set_ylim(0, df_q2bin['rl'].max()*1.1)


        axs[i, 1].text(0.95, 0.95,'$R_T$ ($Q^2$ = '+f'{q2center} GeV$^2$/c$^2$)',transform=axs[i, 1].transAxes,ha='right',va='top',color='gray')
        axs[i, 1].tick_params(which='both', direction='in', top=True, right=True)
        axs[i, 1].minorticks_on()
        axs[i, 1].set_ylabel(r'$R_T$ (GeV$^{-1}$)')
        axs[i, 1].set_ylim(0, RLRT_Q2PLOT_HEIGHTS[q2center][1])

        # add a horizontal line at y=0
        axs[i,0].axhline(y=0, color='gray', alpha=0.5, lw=0.7)
        axs[i,1].axhline(y=0, color='gray', alpha=0.5, lw=0.7)

         # put inset plot at top left corner
        nu_lowW = 0.025 + (0.93**2 + q2center - MASS_NUCLEON**2)/(2 * MASS_NUCLEON)
        nu_highW = 0.025 + (1.23**2 + q2center - MASS_NUCLEON**2)/(2 * MASS_NUCLEON)
        nu_rangeW = nu_highW - nu_lowW
        ChristyBodekFit = sheet_CBfit.loc[sheet_CBfit['q2']==q2center].copy()
        if q2center >= 0.256:
            ax_inset0 = inset_axes(axs[i, 0], width="45%", height="50%", loc='upper left')
            plot_on_rl_subplots(ax_inset0, q2center)
            ax_inset0.yaxis.tick_right()
            # ax_inset0.set_xlim(RLRT_Q2INSET_XLIMS[q2center][0], RLRT_Q2INSET_XLIMS[q2center][1])
            # ax_inset0.set_ylim(0, RLRT_Q2INSET_HEIGHTS[q2center][0])
            ax_inset0.set_xlim(nu_lowW - nu_rangeW, nu_highW + nu_rangeW)
            ax_inset0.set_ylim(0, ChristyBodekFit['rlqe'].max()*2)
            ax_inset0.tick_params(which='both', direction='in', top=True, right=True)
            ax_inset0.minorticks_on()

        if q2center >= 2.75:
            ax_inset1 = inset_axes(axs[i, 1], width="45%", height="50%", loc='upper left')
            plot_on_rt_subplots(ax_inset1, q2center)
            ax_inset1.yaxis.tick_right()
            # ax_inset1.set_xlim(RLRT_Q2INSET_XLIMS[q2center][0], RLRT_Q2INSET_XLIMS[q2center][1])
            # ax_inset1.set_ylim(0, RLRT_Q2INSET_HEIGHTS[q2center][1])
            ax_inset1.set_xlim(nu_lowW - nu_rangeW, nu_highW + nu_rangeW)
            ax_inset1.set_ylim(0, ChristyBodekFit['rtqe'].max()*2)
            ax_inset1.tick_params(which='both', direction='in', top=True, right=True)
            ax_inset1.minorticks_on()

        if q2center >= 1.25:
            # df_q2bin = df_this_analysis.loc[df_this_analysis['q2center']==q2center]
            xrange = df_q2bin['nu'].max() - df_q2bin['nu'].min()
            axs[i, 0].set_xlim(df_q2bin['nu'].min() - xrange*0.1, df_q2bin['nu'].max() + xrange*0.1)
            axs[i, 1].set_xlim(df_q2bin['nu'].min() - xrange*0.1, df_q2bin['nu'].max() + xrange*0.1)


    # add x-axis label only to the last subplot
    axs[-1, 0].set_xlabel(r'$\nu$ (GeV)')
    axs[-1, 1].set_xlabel(r'$\nu$ (GeV)')

    # find unique legend labels, put it at bottom
    unique = dict(zip(labels, handles))
    handles = list(unique.values())
    labels = list(unique.keys())
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=bbox_to_anchor, frameon=False)

    # fig.tight_layout()
    if figshow:
        plt.show()
    plt.close()

    return fig

def plot_cross_section(df : pd.DataFrame, pdf_path : str):
    ds_e0_thetas = []
    for ds in np.sort(df['dataSet'].unique()):
        df_ds = df.loc[df['dataSet']==ds]
        for E0 in np.sort(df_ds['E0'].unique()):
            df_E0 = df_ds.loc[df_ds['E0']==E0]
            for theta in np.sort(df_E0['ThetaDeg'].unique()):
                ds_e0_thetas.append((ds, E0, theta))
    with PdfPages(pdf_path) as pdf:
        n_plots = len(ds_e0_thetas)
        n_pages = int(np.floor(n_plots / 16)+1)
        for p in range(n_pages):
            fig, axs = plt.subplots(nrows=4, ncols=4, figsize=(25,20))
            for i, ax in enumerate(axs.flat):
                if p * 16 + i <= n_plots - 1:
                    ds, e0, theta = ds_e0_thetas[p * 16 + i]
                    df_plot = df.loc[(df['dataSet']==ds) & (df['E0']==e0) & (df['ThetaDeg']==theta)].copy()
                    df_plot = df_plot.sort_values(by='nu')
                    ax.errorbar(df_plot['nu'], df_plot['normCross'], yerr=df_plot['normCrossError'], fmt='o', ms=3,capsize=3,alpha=0.7,
                        label=f'data normalized')
                    ax.errorbar(df_plot['nu'], df_plot['cross'], yerr=df_plot['error'], fmt='o', ms=3,capsize=3,alpha=0.7,
                        label=f'data original')

                    inputs = pd.DataFrame()
                    inputs['nu'] = np.linspace(np.max([df_plot['nu'].min(),0.001]), df_plot['nu'].max(), 100)
                    inputs['e'] = e0
                    inputs['theta'] = theta
                    df_CB = calculate_cross_section_table(inputs)
                    ax.plot(df_CB['nu'], df_CB['xs_total']*12*1000, label='CBfit total', alpha=0.7)
                    ax.plot(df_CB['nu'], df_CB['xs_qe']*12*1000, label='QE', alpha=0.7, linestyle='-')
                    ax.plot(df_CB['nu'], df_CB['xs_inelastic']*12*1000, label='inel', alpha=0.7, linestyle='-')
                    ax.plot(df_CB['nu'], df_CB['xs_mec']*12*1000, label='mec', alpha=0.7, linestyle='-')
                    # ax.plot(df_CB['nu'], df_CB['xs_narrow_states']*12*1000, alpha=0.7, linestyle='-')

                    ax.set_title(f'dataset={ds}:{DATASETS[ds]}, $E_0$={round(e0,5)}, $\\theta$={theta},\nnorm={round(NORMALIZATIONS[ds],4)}, norm_error={round(NORMALIZATION_ERRORS[ds],4)}, syst_error={round(SYSTEMATIC_ERRORS[ds],4)}')
                    ax.tick_params(which='both', direction='in')
                    ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))

                    # plot Ex=40MeV
                    ex_plot = 0.04 
                    nu_plot = ex_plot + (e0-e0/(1+2*e0*(np.sin(0.5 * np.pi * theta/180)**2) / MASS_C12))
                    ax.axvline(nu_plot,linestyle=':',label='Ex = 40 MeV')
                    ax.set_xlim(df_CB['nu'].min(), df_CB['nu'].max())
                    ax.set_ylim(0, None)
                    if i == 0:
                        ax.legend(frameon=False)
            fig.supxlabel('$\\nu$ (GeV)')
            fig.supylabel('cross section (nb/sr/GeV)')
            # fig.legend(loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=4)

            plt.tight_layout()
            plt.show()
            pdf.savefig(fig)
            plt.close()


