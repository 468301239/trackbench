function outDir = generateMOTData(runName)
%generateMOTData  One-command generator for radar+IR fusion MOT data.
%
%  Runs a pre-configured radar + IR scenario, pulls ground truth + per-sensor
%  detections out of the simulation, and writes everything to a fresh output
%  directory in <project_root>/mot_output/.
%
%  USAGE (just type this and press Run):
%    generateMOTData
%
%  OPTIONAL:
%    generateMOTData("radar_ir_mot")     % use a different run file under config/runs/
%
%  DEFAULTS
%    - Run file      : config/runs/radar_ir_mot.json (PSR + IRST, crossing_pair)
%    - Terrain       : rural (occlusion + clutter + horizon masking ON)
%    - Weather       : none
%    - Output root   : <project_root>/mot_output/<run_name>_<timestamp>/
%
%  OUTPUT LAYOUT
%    mot_output/<run_name>_<timestamp>/
%      gt/gt_world.csv            ground truth (frame,time,track_id,x,y,z,vx,vy,vz)
%      det/det_s<i>_<TYPE>.csv    per-sensor detections
%      assoc/det2truth.csv        detection → truth association (-1 = clutter)
%      seqinfo.json               sensor list, targets, degradation, coord frame
%      raw_dataLog.mat            original MATLAB struct (for debugging)
%
%  See also: trackbench.mot.exportMOTFormat, trackbench.config.loadRunFile,
%            trackbench.detections.runDetections

    arguments
        runName (1,1) string = "radar_ir_mot"
    end

    %% 1. Bootstrap paths (match runSingleScenario.m behavior)
    thisFile = mfilename('fullpath');
    root = fileparts(fileparts(thisFile));
    addpath(genpath(fullfile(root, 'src')));

    % loadRunFile reads from pwd/config — cd into the project root first.
    originalDir = pwd;
    cleanupCd = onCleanup(@() cd(originalDir));
    cd(root);

    %% 2. Sanity-check the run file
    runPath = fullfile(root, 'config', 'runs', runName + ".json");
    if ~isfile(runPath)
        error('generateMOTData:runNotFound', ...
            ['Run file not found: %s\n' ...
             'Expected default: config/runs/radar_ir_mot.json\n' ...
             'Pass a different run name as the first argument if needed.'], runPath);
    end

    fprintf('\n');
    fprintf('================================================================\n');
    fprintf('  generateMOTData — radar+IR fusion MOT data generation\n');
    fprintf('  Run file: %s\n', runPath);
    fprintf('  %s\n', char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));
    fprintf('================================================================\n\n');

    %% 3. Build scenario from modular config
    [scenario, config, ~, metas] = trackbench.config.loadRunFile(runName);

    %% 4. Generate detections (with environment degradation baked in)
    envCfg = config.environment;
    if config.degradation.enabled
        if isfield(config.degradation, 'rain_rate_mmhr')
            envCfg.rain_rate_mmhr = config.degradation.rain_rate_mmhr;
        end
    end

    fprintf('[GEN] Running detection pipeline...\n');
    dataLog = trackbench.detections.runDetections( ...
        scenario, config.degradation.enabled, metas, envCfg, config);

    numScans = numel(dataLog.Time);
    fprintf('[GEN] Produced %d scans.\n', numScans);
    if numScans < 2
        error('generateMOTData:tooFewScans', ...
            'Only %d scan(s) generated — scenario may be misconfigured.', numScans);
    end

    %% 5. Attach terrain grid if present (helpful metadata for consumers)
    if isfield(config, 'terrainGrid') && ~isempty(config.terrainGrid)
        dataLog.TerrainGrid = config.terrainGrid;
    end

    %% 6. Export MOT-format files
    timestamp = string(datetime('now','Format','yyyyMMdd_HHmmss'));
    outRunName = runName + "_" + timestamp;
    outDir = trackbench.mot.exportMOTFormat(dataLog, config, ...
        'outRoot', fullfile(root, 'mot_output'), ...
        'runName', outRunName);

    %% 7. Summary
    nGT = 0;
    for i = 1:numScans
        nGT = nGT + numel(dataLog.Truth(:, i));
    end
    nDet = sum(cellfun(@numel, dataLog.Detections));

    fprintf('\n');
    fprintf('================================================================\n');
    fprintf('  DONE.\n');
    fprintf('  Scans        : %d\n', numScans);
    fprintf('  Duration     : %.1f s\n', dataLog.Time(end) - dataLog.Time(1));
    fprintf('  Ground truth : %d rows\n', nGT);
    fprintf('  Detections   : %d rows (incl. clutter)\n', nDet);
    fprintf('  Output       : %s\n', outDir);
    fprintf('================================================================\n\n');
end
