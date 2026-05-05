function manifest = generateMOTDataBatch(opts)
%generateMOTDataBatch  Sweep weather × terrain × targets × seeds and emit a corpus.
%
%  Generates a labelled MOT corpus for training the ECD residual MLP and
%  the MDR contrastive head described in docs/c2f_lmb_algorithm.md §2 and §4.
%
%  Each combination uses the existing radar_ir_mot run as a TEMPLATE; this
%  function programmatically clones it, swaps weather/terrain/targets,
%  invokes the standard simulation pipeline, and exports MOT-format data
%  to mot_output/batch_<timestamp>/<scenario_id>/.
%
%  USAGE
%    generateMOTDataBatch                     % defaults: small smoke set
%    generateMOTDataBatch(struct('full', true))   % full sweep (~hours)
%
%  OPTIONS (struct)
%    .weathers   cell of weather refs OR "none"
%                default: {'none', 'rain/default_rain', 'rain/heavy_rain',
%                          'snow/default_snow', 'fog/default_fog'}
%    .terrains   cell of terrain refs (no .json)
%                default: {'water/default_water', 'rural/default_rural',
%                          'mountain/default_mountain'}
%    .targets    cell of target refs
%                default: {'crossing_pair/default_crossing_pair',
%                          's_maneuver/default_s_maneuver',
%                          'crossing_5way/default_crossing_5way'}
%    .seeds      vector of integer rng seeds. default [1 2 3]
%    .full       boolean. If true expands defaults to the full sweep.
%
%  OUTPUT
%    manifest    struct array, one row per scenario, with fields:
%                  scenario_id, run_file, out_dir, n_scans, n_dets, n_truth
%    A copy is also written as <batch_root>/manifest.csv.
%
%  See also: generateMOTData, trackbench.mot.exportMOTFormat,
%            trackbench.config.loadRunFile

    arguments
        opts.weathers cell = {}
        opts.terrains cell = {}
        opts.targets  cell = {}
        opts.seeds (1, :) double = [1 2 3]
        opts.full (1, 1) logical = false
    end

    % ── Defaults ─────────────────────────────────────────────────────
    if isempty(opts.weathers)
        if opts.full
            opts.weathers = {'none', ...
                             'rain/default_rain', 'rain/heavy_rain', ...
                             'snow/default_snow', ...
                             'fog/default_fog', ...
                             'icing/default_icing'};
        else
            opts.weathers = {'none', 'rain/default_rain', 'fog/default_fog'};
        end
    end
    if isempty(opts.terrains)
        if opts.full
            opts.terrains = {'water/default_water', 'rural/default_rural', ...
                             'mountain/default_mountain', 'urban/default_urban'};
        else
            opts.terrains = {'rural/default_rural', 'mountain/default_mountain'};
        end
    end
    if isempty(opts.targets)
        if opts.full
            opts.targets = {'crossing_pair/default_crossing_pair', ...
                            's_maneuver/default_s_maneuver', ...
                            'crossing_5way/default_crossing_5way'};
        else
            opts.targets = {'crossing_pair/default_crossing_pair'};
        end
    end

    % ── Bootstrap paths ─────────────────────────────────────────────
    thisFile = mfilename('fullpath');
    root = fileparts(fileparts(thisFile));
    addpath(genpath(fullfile(root, 'src')));
    originalDir = pwd;
    cleanupCd = onCleanup(@() cd(originalDir));
    cd(root);

    % ── Output root ─────────────────────────────────────────────────
    timestamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    batchRoot = fullfile(root, 'mot_output', ['batch_' timestamp]);
    if ~exist(batchRoot, 'dir'); mkdir(batchRoot); end
    fprintf('\n');
    fprintf('================================================================\n');
    fprintf('  generateMOTDataBatch  →  %s\n', batchRoot);
    fprintf('  weathers=%d, terrains=%d, targets=%d, seeds=%d\n', ...
        numel(opts.weathers), numel(opts.terrains), numel(opts.targets), numel(opts.seeds));
    fprintf('  total scenarios: %d\n', ...
        numel(opts.weathers) * numel(opts.terrains) * numel(opts.targets) * numel(opts.seeds));
    fprintf('================================================================\n\n');

    % ── Load template ──────────────────────────────────────────────
    templatePath = fullfile(root, 'config', 'runs', 'radar_ir_mot.json');
    if ~isfile(templatePath)
        error('generateMOTDataBatch:noTemplate', ...
            ['Template not found: %s\n' ...
             'Run config/runs/radar_ir_mot.json must exist (created by ' ...
             'the MOT export commit).'], templatePath);
    end
    template = jsondecode(fileread(templatePath));

    % ── Generated runs go to a temp dir under config/runs/_batch/ ──
    runsDir = fullfile(root, 'config', 'runs', '_batch');
    if ~exist(runsDir, 'dir'); mkdir(runsDir); end

    manifest = struct('scenario_id', {}, 'run_file', {}, 'out_dir', {}, ...
                      'weather', {}, 'terrain', {}, 'target', {}, 'seed', {}, ...
                      'n_scans', {}, 'n_dets', {}, 'n_truth', {});

    iCase = 0;
    for w = 1:numel(opts.weathers)
        for t = 1:numel(opts.terrains)
            for tg = 1:numel(opts.targets)
                for s = 1:numel(opts.seeds)
                    iCase = iCase + 1;
                    sid = sprintf('s%04d', iCase);

                    % Clone template with overrides
                    runDef = template;
                    runDef.description = sprintf( ...
                        'BATCH %s — weather=%s terrain=%s target=%s seed=%d', ...
                        sid, opts.weathers{w}, opts.terrains{t}, opts.targets{tg}, opts.seeds(s));
                    runDef.targets = opts.targets{tg};
                    runDef.terrain = opts.terrains{t};
                    runDef.degradation.weather = opts.weathers{w};
                    runDef.cache = struct('use_cached_detections', false, ...
                                          'save_detections',       false);

                    runName = ['_batch/' sid];
                    runJsonPath = fullfile(runsDir, [sid '.json']);
                    fid = fopen(runJsonPath, 'w');
                    fwrite(fid, jsonencode(runDef, 'PrettyPrint', true));
                    fclose(fid);

                    fprintf('[BATCH %d/%d] %s — w=%s | t=%s | tgt=%s | seed=%d\n', ...
                        iCase, numel(opts.weathers)*numel(opts.terrains)*numel(opts.targets)*numel(opts.seeds), ...
                        sid, opts.weathers{w}, opts.terrains{t}, opts.targets{tg}, opts.seeds(s));

                    rng(opts.seeds(s));   % seed BEFORE simulation

                    try
                        [scenario, config, ~, metas] = ...
                            trackbench.config.loadRunFile(runName);

                        envCfg = config.environment;
                        if config.degradation.enabled && isfield(config.degradation,'rain_rate_mmhr')
                            envCfg.rain_rate_mmhr = config.degradation.rain_rate_mmhr;
                        end

                        dataLog = trackbench.detections.runDetections( ...
                            scenario, config.degradation.enabled, metas, envCfg, config);

                        if isfield(config, 'terrainGrid') && ~isempty(config.terrainGrid)
                            dataLog.TerrainGrid = config.terrainGrid;
                        end

                        outDir = trackbench.mot.exportMOTFormat( ...
                            dataLog, config, ...
                            'outRoot', batchRoot, ...
                            'runName', sid);

                        nScans = numel(dataLog.Time);
                        nDets  = sum(cellfun(@numel, dataLog.Detections));
                        nTruth = 0;
                        for ii = 1:nScans
                            nTruth = nTruth + numel(dataLog.Truth(:, ii));
                        end

                        manifest(end+1) = struct(...
                            'scenario_id', sid, ...
                            'run_file',    runJsonPath, ...
                            'out_dir',     outDir, ...
                            'weather',     opts.weathers{w}, ...
                            'terrain',     opts.terrains{t}, ...
                            'target',      opts.targets{tg}, ...
                            'seed',        opts.seeds(s), ...
                            'n_scans',     nScans, ...
                            'n_dets',      nDets, ...
                            'n_truth',     nTruth); %#ok<AGROW>

                        fprintf('         → %s  (scans=%d dets=%d truth=%d)\n\n', ...
                            outDir, nScans, nDets, nTruth);

                    catch ME
                        fprintf(2, '         FAILED: %s\n', ME.message);
                        manifest(end+1) = struct(...
                            'scenario_id', sid, ...
                            'run_file',    runJsonPath, ...
                            'out_dir',     "FAILED: " + string(ME.message), ...
                            'weather',     opts.weathers{w}, ...
                            'terrain',     opts.terrains{t}, ...
                            'target',      opts.targets{tg}, ...
                            'seed',        opts.seeds(s), ...
                            'n_scans',     0, ...
                            'n_dets',      0, ...
                            'n_truth',     0); %#ok<AGROW>
                    end
                end
            end
        end
    end

    % ── Manifest CSV ───────────────────────────────────────────────
    manTbl = struct2table(manifest);
    manCsv = fullfile(batchRoot, 'manifest.csv');
    writetable(manTbl, manCsv);
    fprintf('\n[BATCH] Manifest → %s\n', manCsv);

    % ── Summary ────────────────────────────────────────────────────
    okMask = arrayfun(@(m) ~startsWith(string(m.out_dir), 'FAILED'), manifest);
    fprintf('\n');
    fprintf('================================================================\n');
    fprintf('  DONE.\n');
    fprintf('  Total scenarios : %d\n', numel(manifest));
    fprintf('  Successful      : %d\n', sum(okMask));
    fprintf('  Failed          : %d\n', sum(~okMask));
    if any(okMask)
        scans  = sum([manifest(okMask).n_scans]);
        dets   = sum([manifest(okMask).n_dets]);
        truth  = sum([manifest(okMask).n_truth]);
        fprintf('  Total scans     : %d\n', scans);
        fprintf('  Total detections: %d\n', dets);
        fprintf('  Total truth rows: %d\n', truth);
    end
    fprintf('  Output root     : %s\n', batchRoot);
    fprintf('================================================================\n\n');
end
