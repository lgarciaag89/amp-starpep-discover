package tomocomd;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.stream.Collectors;

import tomocomd.io.ReadPeptideFile;
import tomocomd.model.PeptideContainer;
import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.Instances;
import weka.core.SerializationHelper;

/**
 * Block-wise FASTA prediction for very large inputs. Peptides are read,
 * processed and written {@code blockSize} at a time, so memory stays bounded
 * by the block size instead of the FASTA size.
 *
 * <p>For a nominal class, one CSV is written per class value
 * ({@code <base>_<class>.csv}) with the column descriptors, Peptide_ID,
 * Sequence, Prediction, PositiveScore. Peptides containing characters outside
 * the 20 standard amino acids are not predicted; they are listed in
 * {@code <base>_unpredicted.csv}. A consolidated file with every peptide is
 * also written as {@code <base>_all_complete.csv}.
 * with the columns Peptide_ID, Sequence, Reason. {@code <base>} is the output
 * path without its extension.
 */
public final class StreamingFastaPredictor {

    /**
     * Outcome of a prediction run.
     */
    public record Summary(
            long predicted, long unpredicted, List<Path> outputFiles) {
    }

    static final String SEQUENCE_ATTRIBUTE = "Sequence";
    static final String REASON_ATTRIBUTE = "Reason";
    static final String UNPREDICTED_SUFFIX = "_unpredicted";
    static final String ALL_COMPLETE_SUFFIX = "_all_complete";
    private static final String STANDARD_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY";

    private record FastaRecord(String id, String sequence) {
    }

    private static final class CurrentRecord {
        private String id;
        private final StringBuilder sequence = new StringBuilder();
    }

    private static final class Counters {
        private long predicted;
        private long unpredicted;

        private void add(int[] counts) {
            predicted += counts[0];
            unpredicted += counts[1];
        }

        private long total() {
            return predicted + unpredicted;
        }
    }

    /**
     * Output writers, one per prediction value plus the unpredicted list.
     */
    private static final class Outputs implements AutoCloseable {
        private final Map<String, BufferedWriter> byClass =
                new LinkedHashMap<>();
        private BufferedWriter single;
        private final BufferedWriter unpredicted;
        private final BufferedWriter allComplete;
        private final int descriptorCount;
        private final List<Path> files = new ArrayList<>();

        Outputs(Path output, LoadedModel loaded) throws IOException {
            descriptorCount = loaded.descriptors().size();
            String name = output.getFileName().toString();
            int dot = name.lastIndexOf('.');
            String base = dot > 0 ? name.substring(0, dot) : name;

            Attribute classAttribute = loaded.header().classAttribute();
            try {
                if (classAttribute.isNominal()) {
                    for (int i = 0; i < classAttribute.numValues(); i++) {
                        String value = classAttribute.value(i);
                        Path file = output.resolveSibling(
                                base + "_" + value.replaceAll("[^A-Za-z0-9._-]", "_") + ".csv");
                        byClass.put(value, open(file, loaded.descriptors()));
                    }
                } else {
                    single = open(output.resolveSibling(base + ".csv"),
                            loaded.descriptors());
                }
                unpredicted = open(output.resolveSibling(
                        base + UNPREDICTED_SUFFIX + ".csv"), null);
                allComplete = open(output.resolveSibling(
                        base + ALL_COMPLETE_SUFFIX + ".csv"),
                        loaded.descriptors(), true);
            } catch (IOException | RuntimeException exception) {
                closeQuietly();
                throw exception;
            }
        }

        private BufferedWriter open(Path file, List<String> descriptors)
                throws IOException {
            return open(file, descriptors, false);
        }

        private BufferedWriter open(
                Path file,
                List<String> descriptors,
                boolean includeReason)
                throws IOException {
            if (files.contains(file)) {
                throw new IllegalArgumentException(
                        "Two outputs map to the same file: " + file);
            }
            BufferedWriter writer = Files.newBufferedWriter(
                    file,
                    StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE,
                    StandardOpenOption.TRUNCATE_EXISTING,
                    StandardOpenOption.WRITE);
            try {
                files.add(file);
                if (descriptors == null) {
                    writer.write(StarPepDescriptorExecutor.PEPTIDE_ID_ATTRIBUTE
                            + "," + SEQUENCE_ATTRIBUTE + "," + REASON_ATTRIBUTE);
                    writer.newLine();
                } else {
                    writeHeader(writer, descriptors, includeReason);
                }
                return writer;
            } catch (IOException | RuntimeException exception) {
                files.remove(file);
                try {
                    writer.close();
                } catch (IOException closeException) {
                    exception.addSuppressed(closeException);
                }
                throw exception;
            }
        }

        private void writeHeader(
                BufferedWriter writer,
                List<String> descriptors,
                boolean includeReason)
                throws IOException {
            for (String name : descriptors) {
                writer.write(csvField(name));
                writer.write(',');
            }
            writer.write(StarPepDescriptorExecutor.PEPTIDE_ID_ATTRIBUTE);
            writer.write(',');
            writer.write(SEQUENCE_ATTRIBUTE);
            writer.write(',');
            writer.write(PREDICTION_LABEL);
            writer.write(',');
            writer.write(POSITIVE_SCORE_LABEL);
            if (includeReason) {
                writer.write(',');
                writer.write(REASON_ATTRIBUTE);
            }
            writer.newLine();
        }

        void writePredictedToAllComplete(
                double[] descriptors,
                FastaRecord fastaRecord,
                String prediction,
                double positiveScore) throws IOException {
            for (double value : descriptors) {
                allComplete.write(Double.isNaN(value)
                        ? "?"
                        : Double.toString(value));
                allComplete.write(',');
            }
            allComplete.write(csvField(fastaRecord.id()));
            allComplete.write(',');
            allComplete.write(csvField(fastaRecord.sequence()));
            allComplete.write(',');
            allComplete.write(csvField(prediction));
            allComplete.write(',');
            allComplete.write(Double.isNaN(positiveScore)
                    ? "?"
                    : Double.toString(positiveScore));
            allComplete.write(',');
            allComplete.newLine();
        }

        void writeUnpredictedToAllComplete(
                FastaRecord fastaRecord,
                String reason) throws IOException {
            for (int i = 0; i < descriptorCount; i++) {
                allComplete.write("?,");
            }
            allComplete.write(csvField(fastaRecord.id()));
            allComplete.write(',');
            allComplete.write(csvField(fastaRecord.sequence()));
            allComplete.write(',');
            allComplete.write('?');
            allComplete.write(',');
            allComplete.write('?');
            allComplete.write(',');
            allComplete.write(csvField(reason));
            allComplete.newLine();
        }

        BufferedWriter writerFor(String prediction) {
            return single != null ? single : byClass.get(prediction);
        }

        private List<BufferedWriter> openWriters() {
            List<BufferedWriter> all = new ArrayList<>(byClass.values());
            if (single != null) {
                all.add(single);
            }
            if (unpredicted != null) {
                all.add(unpredicted);
            }
            if (allComplete != null) {
                all.add(allComplete);
            }
            return all;
        }

        private void closeQuietly() {
            for (BufferedWriter writer : openWriters()) {
                try {
                    writer.close();
                } catch (IOException ignored) {
                    // best effort while cleaning up after a failure
                }
            }
        }

        @Override
        public void close() throws IOException {
            IOException failure = null;
            for (BufferedWriter writer : openWriters()) {
                try {
                    writer.close();
                } catch (IOException exception) {
                    if (failure == null) {
                        failure = exception;
                    } else {
                        failure.addSuppressed(exception);
                    }
                }
            }
            if (failure != null) {
                throw failure;
            }
        }
    }

    /**
     * Receives progress after each processed block.
     */
    @FunctionalInterface
    public interface ProgressListener {
        /**
         * @param fraction share of the FASTA file already read (0..1)
         */
        void onBlock(long peptides, double fraction);
    }

    static final String PREDICTION_LABEL = "Prediction";
    static final String POSITIVE_SCORE_LABEL = "PositiveScore";


    /**
     * Classifier, training header, and ordered descriptor names.
     */
    record LoadedModel(
            Classifier model, Instances header, List<String> descriptors) {
    }

    private StreamingFastaPredictor() {
    }

    static LoadedModel loadModel(Path modelPath) throws Exception {
        Objects.requireNonNull(modelPath, "Model path must not be null");
        if (!Files.isRegularFile(modelPath)) {
            throw new IllegalArgumentException(
                    "Model file does not exist or is not a regular file: "
                            + modelPath);
        }
        if (!(SerializationHelper.read(modelPath.toString())
                instanceof Model trainedModel)) {
            throw new IllegalArgumentException(
                    "The file does not contain a StarPep model bundle: "
                            + modelPath);
        }
        Classifier model = trainedModel.getClassifier();
        Instances header = trainedModel.getHeader();

        List<String> descriptors = new ArrayList<>();
        for (int i = 0; i < header.numAttributes(); i++) {
            if (i == header.classIndex()) {
                continue;
            }
            Attribute attribute = header.attribute(i);
            if (!attribute.isNumeric()) {
                throw new IllegalArgumentException(
                        "Unsupported non-numeric descriptor: "
                                + attribute.name());
            }
            if (PREDICTION_LABEL.equals(attribute.name())
                    || StarPepDescriptorExecutor.PEPTIDE_ID_ATTRIBUTE
                    .equals(attribute.name())) {
                throw new IllegalArgumentException(
                        "Model schema uses reserved attribute name: "
                                + attribute.name());
            }
            descriptors.add(attribute.name());
        }
        if (descriptors.isEmpty()) {
            throw new IllegalArgumentException(
                    "At least one descriptor name is required");
        }
        return new LoadedModel(model, header, descriptors);
    }

    /**
     * @return counts of predicted and unpredicted peptides and the files
     */
    public static Summary predict(
            Path modelPath,
            Path fastaFile,
            Path outputFile,
            String positiveClass,
            int threads,
            int blockSize,
            ProgressListener progress) throws Exception {
        Objects.requireNonNull(fastaFile, "FASTA path must not be null");
        Objects.requireNonNull(outputFile, "Output path must not be null");
        Objects.requireNonNull(positiveClass, "Positive class must not be null");
        if (positiveClass.isBlank()) {
            throw new IllegalArgumentException(
                    "Positive class must not be blank");
        }
        if (blockSize < 1) {
            throw new IllegalArgumentException(
                    "Block size must be at least 1");
        }

        LoadedModel loaded = loadModel(modelPath);
        int positiveClassIndex = resolvePositiveClassIndex(loaded, positiveClass);
        PeptidePredictionScheduler scheduler = new PeptidePredictionScheduler(
                loaded.model(), loaded.header(), loaded.descriptors(),
                positiveClassIndex,
                threads);

        Path absoluteOutput = outputFile.toAbsolutePath();
        if (absoluteOutput.getParent() != null) {
            Files.createDirectories(absoluteOutput.getParent());
        }
        return predict(loaded, fastaFile, absoluteOutput, scheduler, blockSize, progress);
    }

    private static int resolvePositiveClassIndex(
            LoadedModel loaded,
            String positiveClass) {
        Attribute classAttribute = loaded.header().classAttribute();
        if (!classAttribute.isNominal()) {
            throw new IllegalArgumentException(
                    "Positive class score is only available for nominal models");
        }
        int classIndex = classAttribute.indexOfValue(positiveClass);
        if (classIndex < 0) {
            List<String> values = new ArrayList<>();
            for (int i = 0; i < classAttribute.numValues(); i++) {
                values.add(classAttribute.value(i));
            }
            throw new IllegalArgumentException(
                    "Positive class was not found in model class values: "
                            + positiveClass + " (available: "
                            + String.join(", ", values) + ")");
        }
        return classIndex;
    }

    private static Summary predict(
            LoadedModel loaded,
            Path fastaFile,
            Path absoluteOutput,
            PeptidePredictionScheduler scheduler,
            int blockSize,
            ProgressListener progress) throws IOException {

        long totalBytes = Math.max(1, Files.size(fastaFile));
        long readBytes = 0;
        Counters counters = new Counters();
        List<Path> files;
        try (BufferedReader reader = Files.newBufferedReader(
                fastaFile, StandardCharsets.UTF_8);
             Outputs outputs = new Outputs(absoluteOutput, loaded)) {
            files = List.copyOf(outputs.files);
            List<FastaRecord> records = new ArrayList<>();
            CurrentRecord current = new CurrentRecord();
            String line;
            while ((line = reader.readLine()) != null) {
                readBytes += line.length() + 1L;
                if (line.startsWith(">")) {
                    appendCurrentRecord(records, current);
                    if (records.size() == blockSize) {
                        counters.add(processBlock(
                                records, scheduler, loaded, outputs));
                        records.clear();
                        if (progress != null) {
                            progress.onBlock(counters.total(),
                                    Math.min(1.0,
                                            (double) readBytes / totalBytes));
                        }
                    }
                    startNewRecord(current, line);
                    continue;
                }
                appendSequenceLine(current, line);
            }
            appendCurrentRecord(records, current);
            if (!records.isEmpty()) {
                counters.add(processBlock(
                        records, scheduler, loaded, outputs));
            }
        }
        if (counters.total() == 0) {
            throw new IllegalArgumentException(
                    "At least one peptide is required");
        }
        return new Summary(counters.predicted, counters.unpredicted, files);
    }

    private static void startNewRecord(CurrentRecord current, String headerLine) {
        current.id = headerLine.substring(1).trim();
        if (current.id.isEmpty()) {
            throw new IllegalArgumentException(
                    "FASTA contains an empty peptide ID");
        }
        current.sequence.setLength(0);
    }

    private static void appendCurrentRecord(
            List<FastaRecord> records,
            CurrentRecord current) {
        if (current.id != null) {
            records.add(new FastaRecord(current.id, current.sequence.toString()));
        }
    }

    private static void appendSequenceLine(CurrentRecord current, String line) {
        if (line.isBlank()) {
            return;
        }
        if (current.id == null) {
            throw new IllegalArgumentException(
                    "FASTA sequence found before the first ID");
        }
        current.sequence.append(line.strip());
    }

    /**
     * @return {predicted, unpredicted} counts for the block
     */
    private static int[] processBlock(
            List<FastaRecord> records,
            PeptidePredictionScheduler scheduler,
            LoadedModel loaded,
            Outputs outputs) throws IOException {
        List<FastaRecord> valid = new ArrayList<>();
        StringBuilder fasta = new StringBuilder();
        for (FastaRecord fastaRecord : records) {
            String reason = unpredictableReason(fastaRecord.sequence());
            if (reason == null) {
                valid.add(fastaRecord);
                fasta.append('>').append(fastaRecord.id()).append('\n')
                        .append(fastaRecord.sequence()).append('\n');
            } else {
                outputs.unpredicted.write(csvField(fastaRecord.id()) + ','
                        + csvField(fastaRecord.sequence()) + ','
                        + csvField(reason));
                outputs.unpredicted.newLine();
                outputs.writeUnpredictedToAllComplete(fastaRecord, reason);
            }
        }
        if (valid.isEmpty()) {
            return new int[]{0, records.size()};
        }

        PeptideContainer peptides = ReadPeptideFile.readPeptideFile(
                new ByteArrayInputStream(
                        fasta.toString().getBytes(StandardCharsets.UTF_8)));
        if (peptides.size() != valid.size()) {
            throw new IllegalArgumentException(
                    "FASTA peptide ID count does not match peptide count: "
                            + valid.size() + " vs " + peptides.size());
        }

        PeptidePredictionScheduler.Result result = scheduler.run(peptides);
        for (int i = 0; i < valid.size(); i++) {
            String prediction = formatPrediction(
                    result.predictions()[i],
                    loaded.header().classAttribute());
            BufferedWriter writer = outputs.writerFor(prediction);
            for (double value : result.descriptors()[i]) {
                writer.write(Double.isNaN(value)
                        ? "?"
                        : Double.toString(value));
                writer.write(',');
            }
            writer.write(csvField(valid.get(i).id()));
            writer.write(',');
            writer.write(csvField(valid.get(i).sequence()));
            writer.write(',');
            writer.write(csvField(prediction));
            writer.write(',');
            double positiveScore = result.positiveScores()[i];
            writer.write(Double.isNaN(positiveScore)
                    ? "?"
                    : Double.toString(positiveScore));
            writer.newLine();
            outputs.writePredictedToAllComplete(
                    result.descriptors()[i],
                    valid.get(i),
                    prediction,
                    positiveScore);
        }
        return new int[]{valid.size(), records.size() - valid.size()};
    }

    /**
     * @return why the sequence cannot be predicted, or null if it can
     */
    static String unpredictableReason(String sequence) {
        if (sequence.isEmpty()) {
            return "Empty sequence";
        }
        Set<Character> invalid = new LinkedHashSet<>();

        sequence.chars().forEach(c -> {
            if (STANDARD_AMINO_ACIDS.indexOf(Character.toUpperCase(c)) < 0) {
                invalid.add((char) c);
            }
        });

        if (invalid.isEmpty()) {
            return null;
        }

        String invalidString = invalid.stream().map(String::valueOf).collect(Collectors.joining(", "));
        return "Non-standard amino acid character(s): " + invalidString;
    }


    /**
     * Same quoting and spreadsheet-formula protection as CSVManage.
     */
    private static String csvField(String value) {
        String safe = CSVManage.startsWithFormula(value) ? "'" + value : value;
        if (safe.contains(",") || safe.contains("\"")
                || safe.contains("\n") || safe.contains("\r")) {
            return "\"" + safe.replace("\"", "\"\"") + "\"";
        }
        return safe;
    }

    static String formatPrediction(
            double prediction,
            Attribute classAttribute) {
        if (Double.isNaN(prediction)) {
            return "?";
        }
        if (!classAttribute.isNominal()) {
            return Double.toString(prediction);
        }
        int classIndex = (int) prediction;
        if (prediction != classIndex
                || classIndex < 0
                || classIndex >= classAttribute.numValues()) {
            throw new IllegalStateException(
                    "Classifier returned an invalid nominal class index: "
                            + prediction);
        }
        return classAttribute.value(classIndex);
    }
}
